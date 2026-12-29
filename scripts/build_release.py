"""Build the public data release (Hugging Face Datasets / Zenodo).

Reads:  processed/splits/{dev,correction,test,excluded,rewrites}.csv   (scripts/make_splits.py)
        processed/reference/{codes,notes,explanations}.csv, README.md (scripts/build_reference.py)
        processed/DATA_REPORT.md, processed/splits/SPLITS_REPORT.md
        runs/<run_id>/{predictions.jsonl,config.json,metrics.json}  (PRED_RUNS)
        processed/v1_outputs/predictions_all.csv                    (scripts/parse_v1_outputs.py)
        runs/_analysis/b8_leak/b8_exa_test_flags.csv + B8 cited results (via paper_scripts/b8_leak_sites.build)
Writes: release/   (gitignored; nothing is uploaded by this script)
    data/<split>.csv + .jsonl      dev, correction, test, excluded, rewrites
    reference/<name>.csv + .jsonl  codes, notes, explanations_index (TN VED of Uzbekistan, 2022; no explanation texts)
    predictions/<run_id>/          codes, scores, counts and ids only (EXTRA_KEYS; check_code_only)
    analysis/v1_stored_outputs.*   stored v1 bot outputs for the leak audit (no texts, no file names)
    analysis/b8_leak_flags.*       B8 code / text leak flags and site group per test item (no URLs, domains, texts)
    docs/                          DATA_REPORT.md, SPLITS_REPORT.md, REFERENCE_README.md,
                                   SPLIT_HASHES.md + split_hashes.json (internal vs released split hashes, id links)
    README.md                      dataset card (Hugging Face YAML header + data statement)
    PRIVACY_CHECK.md               regex re-check of all release texts (counts and row ids only)
    CHECKSUMS.sha256               sha256 of every file (format of `sha256sum -c`)

- Codes stay strings ("0101210000"), in CSV and in JSONL.
- The privacy re-check uses the patterns of scripts/clean_data.py plus bare 9- and 14-digit
  numbers (INN / PINFL-like). It reports; it does not change any text.
- The reference files are official public documents; the privacy check skips them.

Run: uv run python scripts/build_release.py
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "processed" / "splits"
REF = ROOT / "processed" / "reference"
OUT = ROOT / "release"

DATA_FILES = ["dev", "correction", "test", "excluded", "rewrites"]
REF_FILES = ["codes", "notes"]
# Owner decision 26 Dec 2026 (late): explanation texts are NOT released. They match the EAEU Explanatory
# Notes (EEC Board Recommendation No. 21 of 7 Nov 2017), and we have no licence to redistribute them.
# The release has an index without texts and points to the EEC source.
EXPL_INDEX = "explanations_index"
# columns that hold free text (privacy check)
TEXT_COLS = {"text", "rewrite_text", "original_text"}
# columns that hold an id for the report
ID_COLS = ["pair_id", "rewrite_pair_id"]
INT_COLS = {"n_chars", "n_rows"}
FLOAT_COLS = {"word_overlap"}
BOOL_COLS = {"maybe_truncated", "code_in_text"}

csv.field_size_limit(sys.maxsize)


def load_privacy_patterns() -> dict[str, re.Pattern]:
    spec = importlib.util.spec_from_file_location("clean_data", ROOT / "scripts" / "clean_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pats = dict(mod.PRIVACY_PATTERNS)
    # INN (9 digits, Uzbekistan) / PINFL (14 digits): bare numbers without a label.
    # Broad: weights, serial numbers and article numbers match too.
    pats["bare_9_or_14_digits"] = re.compile(r"(?<![\d.,])(?:\d{9}|\d{14})(?![\d.,])")
    return pats


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames), list(r)


def typed(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if k in INT_COLS and v != "":
            out[k] = int(v)
        elif k in FLOAT_COLS and v != "":
            out[k] = float(v)
        elif k in BOOL_COLS and v in ("True", "False"):
            out[k] = v == "True"
        else:
            out[k] = v  # codes and ids stay strings
    return out


def write_pair(name: str, folder: Path, header: list[str], rows: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    with (folder / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(typed(r), ensure_ascii=False) + "\n")


def check_codes(name: str, header: list[str], rows: list[dict]) -> None:
    if "code" not in header:
        return
    bad = [r["code"] for r in rows if not re.fullmatch(r"\d{10}", r["code"])]
    if bad:
        raise SystemExit(f"{name}: {len(bad)} codes are not 10-digit strings, e.g. {bad[:3]}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# Vehicle engine, chassis and body numbers identify one vehicle, like a VIN (VINs are masked in cleaning).
# The release masks them as [ENGINE] / [CHASSIS]; the evaluated texts kept them (manual review, 26 Dec 2026).
_VEH_ID = r"(?=[A-Z0-9]*\d{4})[A-Z0-9]{6,}"
VEHICLE_ID_PATTERNS = [
    (re.compile(r"((?:№\s*)?(?:дв(?:иг)?\.?|двигател[ья])\s*-?\s*(?:№|N|номер)?\s*:?\s*)"
                rf"({_VEH_ID}(?:\s*,\s*{_VEH_ID})*)", re.I), "[ENGINE]"),
    (re.compile(r"((?:№\s*)?(?:шасси|кузова?)\s*(?:№|N|номер)?\s*:?\s*)" rf"({_VEH_ID})", re.I), "[CHASSIS]"),
]


def mask_vehicle_ids(text: str) -> tuple[str, int]:
    """Replace engine / chassis / body numbers after their label; return (text, number of masks)."""
    n = 0
    for pat, tag in VEHICLE_ID_PATTERNS:
        text, k = pat.subn(lambda m, t=tag: m.group(1) + t, text)
        n += k
    return text, n


# Predictions of the test runs and the matched-set-size dev runs (codes and scores only), so the tables can be recomputed
# without API calls. Reasoning texts, query analyses, search results (third-party pages) and the
# request cache are not released: the prompts hold the explanation texts (see License).
PRED_RUNS = ["v2_noex_test", "v2_ex_test", "v1_mini_test", "a1_nonotes_test", "a3_haikuanalysis_test",
             "a4_beam1_test", "b1_bm25_test", "b2_bgem3_test", "b2_te3l_test", "b3_hybrid_bgem3_test",
             "b3_hybrid_te3l_test", "b4_rerank_bgem3_test", "b5_dsflash_test", "b6_v1_stored_test",
             "b7_sonnet56_test", "b8_exa_test", "b9_codelist_test", "b9h_codelist_test", "b9sh_codelist_test",
             "b10_flat_test", "v2c3_noex_dev200", "b9_codelist_dev200", "b9sh_codelist_dev", "b10_flat_dev"]
PRED_KEYS = ["pair_id", "system", "ranked_codes", "selected_codes", "latency_s", "cost_usd", "tokens_in",
             "tokens_out", "n_llm_calls", "n_search_calls", "error"]
# Extras kept: codes, code prefixes, scores, counts, flags, timings and run ids only (the analysis scripts
# in research/analysis/ read them). Every kept value is checked by check_code_only(); a free-text value stops
# the build. Not kept (free text, third-party pages or names): analysis, views, heading_reasoning, reasoning,
# raw_text, search_results, expanded_query, improved_query_node3, node5_query, notes_text, explanations_text,
# final_explanation, llm_calls, llm_errors, model, provider, finish_reason, file (B6 result file name).
EXTRA_KEYS = [
    # v2 family (v2, A1, A3, A4): headings, codes and scores per step
    "llm_headings", "candidate_headings", "retrieval_top", "heading_scores", "heading_samples", "agreement",
    "beams", "code_scores", "examples", "fallback_heading", "timings",
    # v1 rebuild: candidate codes and filter sets
    "mode", "invalid_query", "candidates", "candidate_scores", "self_learn_codes", "notes_permitted",
    "notes_forbidden", "explanations_permitted", "explanations_forbidden", "final_permitted", "final_forbidden",
    "fallback_unfiltered", "permitted_invalid", "permitted_matched_nothing", "dynamic_codes", "backfill_codes",
    "parse_fallbacks", "node_latency_s", "n_chat_calls", "n_embed_calls",
    # retrieval baselines (B1-B4): scores of ranked_codes
    "scores",
    # LLM baselines (B5, B7, B8): parsed codes and parse counts
    "parse_source", "n_raw", "dropped_not_in_candidates", "truncated", "codes", "n_invalid", "invalid_share",
    "not_10_digits", "n_search_reported",
    # B9 family and B10
    "b7_codes", "b7_n_invalid", "prefixes", "n_subtree_codes", "step2_codes", "fallback_b7", "parsed", "pool",
    # B6 stored v1 outputs: run id (bot result message number), row, run time, stored scoring
    "result_msg", "row", "time", "stored_n_codes", "stored_hit", "stored_rank", "stored_true_code",
    # cost and latency
    "usage", "cost_usd_uncached", "n_cached_calls", "runner_wall_s",
]
# enum strings allowed in kept extras (all other strings must be codes, numbers or a timestamp)
EXTRA_ENUMS = {"parsed", "none", "regex", "excel", "query", "True", "False", ""}
_CODE_OR_NUM = re.compile(r"\d{1,10}(?:\.\d+)?")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}")
_DICT_KEY = re.compile(r"[a-z0-9_]{1,40}")


def check_code_only(v, where: str) -> None:
    """Stop the build if a kept value holds anything but codes, numbers, flags, timestamps or enums."""
    if v is None or isinstance(v, (bool, int, float)):
        return
    if isinstance(v, str):
        if v in EXTRA_ENUMS or _CODE_OR_NUM.fullmatch(v) or _TIMESTAMP.fullmatch(v):
            return
        raise SystemExit(f"free text in kept extras at {where}: {v[:40]!r}")
    if isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            check_code_only(x, f"{where}[{i}]")
        return
    if isinstance(v, dict):
        for k, x in v.items():
            if not _DICT_KEY.fullmatch(str(k)):
                raise SystemExit(f"unexpected dict key in kept extras at {where}: {str(k)[:40]!r}")
            check_code_only(x, f"{where}.{k}")
        return
    raise SystemExit(f"unexpected type in kept extras at {where}: {type(v).__name__}")


def _numeric_dict(d) -> dict:
    return {k: v for k, v in d.items() if isinstance(v, (int, float))} if isinstance(d, dict) else d


def slim_prediction(d: dict) -> dict:
    out = {k: d.get(k) for k in PRED_KEYS}
    ex = d.get("extras") or {}
    keep = {k: ex[k] for k in EXTRA_KEYS if k in ex}
    if "beams" in keep:  # keep heading, scored codes and the parse flag; drop the reasoning text
        keep["beams"] = [{k: b.get(k) for k in ("heading", "codes", "parsed") if k in b} if isinstance(b, dict)
                         else b for b in keep["beams"]]
    if "examples" in keep:  # retrieved correction examples: keep (code, score), never the example text
        keep["examples"] = [[e[0], e[1]] if isinstance(e, (list, tuple)) and len(e) >= 2 else e
                            for e in keep["examples"]]
    for k in ("usage", "timings", "node_latency_s", "parse_fallbacks"):
        if k in keep:
            keep[k] = _numeric_dict(keep[k])
    check_code_only(keep, f"{d.get('system')}:{d.get('pair_id')}:extras")
    out["extras"] = keep
    return out


def write_predictions(out_dir: Path) -> int:
    n = 0
    for run in PRED_RUNS:
        src = ROOT / "runs" / run
        dst = out_dir / run
        dst.mkdir(parents=True)
        with open(src / "predictions.jsonl", encoding="utf-8") as f, \
                open(dst / "predictions.jsonl", "w", encoding="utf-8") as g:
            for line in f:
                g.write(json.dumps(slim_prediction(json.loads(line)), ensure_ascii=False) + "\n")
                n += 1
        for name in ("config.json", "metrics.json"):
            if (src / name).exists():
                # drop the local project path (e.g. index folders in the v1 config)
                text = (src / name).read_text(encoding="utf-8").replace(str(ROOT) + "/", "")
                (dst / name).write_text(text, encoding="utf-8")
    return n


# Stored outputs of the deployed v1 bot (2025), the input of the v1 leak audit (research/analysis/leakage.py,
# columns used: result_msg, time, leak, pair_id, split, true_code, hit). Made by scripts/parse_v1_outputs.py.
V1_STORED = ROOT / "processed" / "v1_outputs" / "predictions_all.csv"
V1_NAME = "v1_stored_outputs"
V1_KEEP = ["result_msg", "row", "time", "leak", "pair_id", "split", "true_code", "n_codes", "hit", "rank", "codes"]
V1_DROPPED = {
    "file": "name of the bot result file (not released, like the source file names)",
    "text": "query or goods text sent to the bot; the unlinked rows hold texts of bot users that are not in the data",
}
_V1_CHECK = {
    "result_msg": re.compile(r"\d{1,10}"), "row": re.compile(r"\d{1,6}"), "time": re.compile(r"(?:" + _TIMESTAMP.pattern + r")?"),
    "leak": re.compile(r"clean|leaky"), "pair_id": re.compile(r"(?:[0-9a-f]{12})?"),
    "split": re.compile(r"(?:dev|correction|test|excluded|rewrite)?"), "true_code": re.compile(r"(?:\d{10})?"),
    "n_codes": re.compile(r"\d{1,4}"), "hit": re.compile(r"(?:True|False)?"), "rank": re.compile(r"(?:\d{1,4})?"),
    "codes": re.compile(r"(?:\d{10}(?: \d{10})*)?"),
}
B8_NAME = "b8_leak_flags"
B8_FLAGS = ROOT / "runs" / "_analysis" / "b8_leak" / "b8_exa_test_flags.csv"
B8_FLAG_KEEP = ["n_results", "exact_text", "exact_line", "max_ngram", "gold_and_text_same_result", "any_leak"]
B8_DROPPED = {
    "domains": "domains of the cited search results (third-party sites)",
    "leak_urls": "URLs of the cited pages with the text leak",
    "gold_urls": "URLs of the cited pages with the gold code",
    "error": "empty for every item",
    "hit, hit_at_1, hit_at_10, rr": "recomputable from predictions/b8_exa_test/",
}
B8_COLS = ["pair_id", "code_leak", "text_leak", "site_group", "n_gold_pages", "n_gold_pages_tariff",
           "n_gold_pages_record", "n_gold_pages_seller", "n_gold_pages_other", "record_trade", "record_registry",
           "record_seller", "record_page_has_text_leak"] + B8_FLAG_KEEP


def v1_stored_rows() -> list[dict]:
    """Slim copy of the stored v1 outputs: run id, row, time, leak flag, pair id, gold, returned codes in order."""
    header, rows = read_csv(V1_STORED)
    missing = [c for c in V1_KEEP if c not in header]
    if missing:
        raise SystemExit(f"{V1_STORED.name}: columns missing: {missing}")
    out = []
    for i, r in enumerate(rows):
        s = {c: r[c] for c in V1_KEEP}
        for c, p in _V1_CHECK.items():
            if not p.fullmatch(s[c]):
                raise SystemExit(f"{V1_STORED.name} row {i + 2}: unexpected value in {c}: {s[c][:40]!r}")
        out.append(s)
    return out


def write_v1_stored(folder: Path, rows: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{V1_NAME}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=V1_KEEP)
        w.writeheader()
        w.writerows(rows)
    with (folder / f"{V1_NAME}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            j = {**r, "result_msg": int(r["result_msg"]), "row": int(r["row"]), "n_codes": int(r["n_codes"]),
                 "hit": {"True": True, "False": False}.get(r["hit"]), "rank": int(r["rank"]) if r["rank"] else None,
                 "codes": r["codes"].split()}
            f.write(json.dumps(j, ensure_ascii=False) + "\n")


def b8_leak_rows() -> list[dict]:
    """Per test item: B8 code leak, text leak and site group (logic of research/analysis/paper_scripts/b8_leak_sites.py)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from research.analysis.paper_scripts import b8_leak_sites as bls

    bd = bls.build()
    if bd["mismatch"]:
        raise SystemExit(f"B8 code-leak flags differ from the cited results for {len(bd['mismatch'])} items")
    _, flags = read_csv(B8_FLAGS)
    fl = {r["pair_id"]: r for r in flags}
    group_of = {}
    for name, mask in bd["groups"].items():
        for i in bd["ids"]:
            if mask[i]:
                if i in group_of:
                    raise SystemExit(f"B8 item {i} is in two site groups")
                group_of[i] = name
    site = {"code leak: tariff only": "tariff only", "code leak: record": "record", "code leak: other": "other",
            "text leak only (no code leak)": "none", "no leak": "none"}
    ex = bd["extra"]
    out = []
    for i in bd["ids"]:
        types = Counter(x["type"] for x in bd["pages"].get(i, []))
        r = {"pair_id": i, "code_leak": bool(bd["code"][i]), "text_leak": bool(bd["text"][i]),
             "site_group": site[group_of[i]], "n_gold_pages": sum(types.values()),
             "n_gold_pages_tariff": types[bls.T], "n_gold_pages_record": types[bls.R],
             "n_gold_pages_seller": types[bls.S], "n_gold_pages_other": types[bls.O],
             "record_trade": bool(ex["code leak: record, trade/shipment data"][i]),
             "record_registry": bool(ex["code leak: record, conformity or product registry"][i]),
             "record_seller": bool(ex["code leak: record, seller/product page"][i]),
             "record_page_has_text_leak": bool(ex["code leak: record, same page has the text leak"][i])}
        for c in B8_FLAG_KEEP:
            v = fl[i][c]
            r[c] = v == "True" if v in ("True", "False") else int(v)
        out.append(r)
    return out


def write_b8_flags(folder: Path, rows: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{B8_NAME}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=B8_COLS)
        w.writeheader()
        w.writerows(rows)
    with (folder / f"{B8_NAME}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({c: r[c] for c in B8_COLS}, ensure_ascii=False) + "\n")


def csv_bytes(header: list[str], rows: list[dict]) -> bytes:
    """The bytes write_pair writes for a CSV (same writer settings)."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=header)
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def short_hash(b: bytes) -> str:
    """Same algorithm as research.eval.score.split_hash: first 12 hex chars of sha256 of the CSV bytes."""
    return hashlib.sha256(b).hexdigest()[:12]


def split_checks(tables: dict, internal: dict, mask_stats: dict, v1_rows: list[dict], b8_rows: list[dict]) -> dict:
    """Internal vs released split hashes, masked items per split, and the pair_id links of predictions and audits."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from research.eval.score import split_hash

    res = {"splits": {}, "prediction_runs": {}, "v1_stored_outputs": {}, "b8_leak_flags": {}}
    for name in DATA_FILES:
        header, rows = tables[name]
        raw = (SPLITS / f"{name}.csv").read_bytes()
        internal_h = split_hash(name)
        if short_hash(raw) != internal_h:
            raise SystemExit(f"{name}: hash algorithm differs from research.eval.score.split_hash")
        res["splits"][name] = {
            "rows": len(rows), "internal_hash": internal_h,
            "released_hash": short_hash((OUT / "data" / f"{name}.csv").read_bytes()),
            "reserialized_internal_equals_internal": csv_bytes(header, internal[name]) == raw,
            "items_with_mask": mask_stats[name]["items"], "masks": mask_stats[name]["masks"],
            "masks_by_tag": mask_stats[name]["by_tag"],
            "rows_differ_from_internal": sum(a != b for a, b in zip(rows, internal[name])),
        }
    ids = {name: {r["pair_id"] for r in tables[name][1]} for name in DATA_FILES if "pair_id" in tables[name][0]}
    for run in PRED_RUNS:
        cfg = json.loads((ROOT / "runs" / run / "config.json").read_text(encoding="utf-8"))
        split = cfg.get("split")
        pids = [json.loads(line)["pair_id"] for line in open(ROOT / "runs" / run / "predictions.jsonl", encoding="utf-8")]
        res["prediction_runs"][run] = {
            "split": split, "n": len(pids), "n_in_released_split": sum(p in ids.get(split, set()) for p in pids),
            "recorded_split_hash": cfg.get("split_hash"),
            "recorded_equals_internal": cfg.get("split_hash") == res["splits"].get(split, {}).get("internal_hash")}
        if cfg.get("import_checks"):
            res["prediction_runs"][run]["import_checks"] = cfg["import_checks"]
    every = set().union(*ids.values())
    linked = [r for r in v1_rows if r["pair_id"]]
    res["v1_stored_outputs"] = {"rows": len(v1_rows), "rows_with_pair_id": len(linked),
                                "pair_ids_in_released_data": sum(r["pair_id"] in every for r in linked),
                                "split_column_matches": sum(r["pair_id"] in ids.get(r["split"], set()) for r in linked)}
    res["b8_leak_flags"] = {"rows": len(b8_rows), "pair_ids_in_released_test": sum(r["pair_id"] in ids["test"]
                                                                                   for r in b8_rows)}
    return res


def split_hash_doc(sc: dict) -> str:
    L = ["# Split hashes and item ids", "",
         f"Made by `scripts/build_release.py` on {date.today().isoformat()}. Machine-readable copy: `split_hashes.json`.",
         "", "## Hashes", "",
         "Hash = first 12 hex characters of the SHA-256 of the CSV file bytes",
         "(the algorithm of `research.eval.score.split_hash`; every `predictions/<run_id>/config.json`",
         "and `metrics.json` records it as `split_hash`). The paper (Table 1) gives the internal hashes.",
         "The internal files are not released. The released texts differ from them only by the release masks",
         "(`[ENGINE]` / `[CHASSIS]` for vehicle engine, chassis and body numbers). Ids, codes and all other",
         "columns are the same, in the same row order, written with the same CSV writer.", "",
         "| Split | Rows | Internal hash | Released hash | Items with >= 1 mask | Masks |", "|---|---|---|---|---|---|"]
    for name, s in sc["splits"].items():
        L.append(f"| {name} | {s['rows']} | `{s['internal_hash']}` | `{s['released_hash']}` | "
                 f"{s['items_with_mask']} | {s['masks']} |")
    L += ["", "Check a released file: `python -c \"import hashlib,sys; "
          "print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest()[:12])\" data/test.csv`.", "",
          "## Item ids", "",
          "The released `pair_id` is the internal `pair_id`. The predictions, the v1 stored outputs and the B8 leak",
          "flags use the same ids, so they join to `data/<split>.*` on `pair_id`.", "",
          "| Run | Split | Predictions | Ids in the released split | Recorded split hash |", "|---|---|---|---|---|"]
    for run, r in sc["prediction_runs"].items():
        note = "" if r["recorded_equals_internal"] else " (differs: see below)"
        L.append(f"| `{run}` | {r['split']} | {r['n']} | {r['n_in_released_split']} | `{r['recorded_split_hash']}`{note} |")
    odd = [run for run, r in sc["prediction_runs"].items() if not r["recorded_equals_internal"]]
    if odd:
        L += ["", "Runs whose recorded split hash differs from the internal hash of the current file: "
              + ", ".join(f"`{x}`" for x in odd) + ".",
              "The internal split file had other bytes when these runs were made.",
              "Their pair ids are all in the current released split (table above)."]
        for run in odd:
            ic = sc["prediction_runs"][run].get("import_checks")
            if ic:
                L.append(f"`{run}` import check (`config.json`): " + ", ".join(f"{k} {v}" for k, v in ic.items()) + ".")
    v, b = sc["v1_stored_outputs"], sc["b8_leak_flags"]
    L += ["", f"- `analysis/{V1_NAME}.*`: {v['rows']} rows; {v['rows_with_pair_id']} have a `pair_id`; "
          f"{v['pair_ids_in_released_data']} of them are in `data/` (dev, correction, test, excluded); "
          f"{v['split_column_matches']} are in the split named in the `split` column.",
          f"- `analysis/{B8_NAME}.*`: {b['rows']} rows; {b['pair_ids_in_released_test']} pair ids are in `data/test.*`."]
    return "\n".join(L) + "\n"

def privacy_check(tables: dict[str, tuple[list[str], list[dict]]], pats: dict[str, re.Pattern]) -> tuple[str, dict]:
    hits = defaultdict(lambda: defaultdict(set))  # cat -> file -> ids
    n_match = Counter()
    for name, (header, rows) in tables.items():
        id_col = next(c for c in ID_COLS if c in header)
        for r in rows:
            for col in TEXT_COLS & set(header):
                for cat, p in pats.items():
                    found = p.findall(r[col])
                    if found:
                        n_match[cat] += len(found)
                        hits[cat][f"{name}.{col}"].add(r[id_col])
    L = ["# Privacy re-check of the release texts", "",
         f"Made by `scripts/build_release.py` on {date.today().isoformat()}.",
         "Scope: every free-text column in `data/` (text, rewrite_text, original_text).",
         "The reference files are official public documents and are not checked.",
         "Patterns: `PRIVACY_PATTERNS` in `scripts/clean_data.py`, plus bare 9- or 14-digit numbers (INN / PINFL-like).",
         "The patterns are broad. A match is a candidate for review, not proof of personal data.",
         "This file lists row ids only, never the texts or the matched strings.", "",
         "## Manual review (26 Dec 2026)", "",
         "Every flagged row of the previous build (19 rows) was reviewed in context.",
         "None holds personal data: the matches are product article numbers, part, order and serial numbers,",
         "cosmetic shade codes (the `passport` matches), a GOST standard number, and vehicle engine numbers.",
         "Vehicle engine, chassis and body numbers are now masked as `[ENGINE]` / `[CHASSIS]`, like VINs.",
         "The remaining matches below are of the kinds listed above.", "",
         "## Counts", "",
         "| Category | Matches | Rows (id, column) |", "|---|---|---|"]
    for cat in pats:
        n_rows = sum(len(v) for v in hits[cat].values())
        L.append(f"| {cat} | {n_match[cat]} | {n_rows} |")
    L += ["", "## Row ids by category", ""]
    for cat in pats:
        if not hits[cat]:
            continue
        L.append(f"### {cat}")
        for where, ids in sorted(hits[cat].items()):
            L.append(f"- `{where}` ({len(ids)}): " + ", ".join(f"`{i}`" for i in sorted(ids)))
        L.append("")
    summary = {cat: (n_match[cat], sum(len(v) for v in hits[cat].values())) for cat in pats}
    return "\n".join(L) + "\n", summary


def analysis_privacy_section() -> str:
    L = ["", "## Prediction and analysis files", "",
         "These files hold no free-text columns. The builder checks every kept value: codes, code prefixes,",
         "numbers, flags, timestamps and a few fixed labels only. Any other string stops the build.", "",
         "- `predictions/<run_id>/predictions.jsonl`: `extras` keeps only `EXTRA_KEYS` of `scripts/build_release.py`.",
         "  Not kept: reasoning texts, query analyses, text views, search results (URLs, titles, page texts),",
         "  raw model outputs, model and provider names, and the B6 result file name.",
         "  Retrieved examples keep only (code, score), never the example text.",
         f"- `analysis/{V1_NAME}.*`: columns {', '.join(f'`{c}`' for c in V1_KEEP)}. Dropped:"]
    L += [f"  - `{c}`: {why}" for c, why in V1_DROPPED.items()]
    L += [f"- `analysis/{B8_NAME}.*`: columns {', '.join(f'`{c}`' for c in B8_COLS)}. Dropped:"]
    L += [f"  - `{c}`: {why}" for c, why in B8_DROPPED.items()]
    return "\n".join(L) + "\n"


def card(tables: dict, ref_counts: dict, sc: dict) -> str:
    hash_rows = "\n".join(f"| {k} | {v['rows']} | `{v['internal_hash']}` | `{v['released_hash']}` | {v['items_with_mask']} |"
                          for k, v in sc["splits"].items())
    n = {k: len(v[1]) for k, v in tables.items()}
    split_rows = [r for k in ("dev", "correction", "test") for r in tables[k][1]]
    n_codes = len({r["code"] for r in split_rows})
    n_chapters = len({r["chapter"] for r in split_rows})
    n_trunc = sum(r.get("maybe_truncated") == "True" for r in split_rows)
    src = Counter(r["source_group"] for r in split_rows)
    rw_split = Counter(r["original_split"] for r in tables["rewrites"][1])
    return f"""---
pretty_name: "TN VED Uzbekistan: free-text goods descriptions with 10-digit codes"
language:
- ru
license: cc-by-4.0
task_categories:
- text-classification
task_ids:
- multi-class-classification
size_categories:
- 1K<n<10K
tags:
- customs
- harmonized-system
- tn-ved
- hierarchical-classification
configs:
- config_name: pairs
  default: true
  data_files:
  - split: dev
    path: data/dev.jsonl
  - split: correction
    path: data/correction.jsonl
  - split: test
    path: data/test.jsonl
- config_name: rewrites
  data_files:
  - split: train
    path: data/rewrites.jsonl
- config_name: excluded
  data_files:
  - split: train
    path: data/excluded.jsonl
- config_name: codes_2022
  data_files:
  - split: train
    path: reference/codes.jsonl
- config_name: notes_2022
  data_files:
  - split: train
    path: reference/notes.jsonl
- config_name: explanations_index_2022
  data_files:
  - split: train
    path: reference/explanations_index.jsonl
---

# TN VED Uzbekistan: goods descriptions with 10-digit codes

Code: https://github.com/bobokhon-ab/tnved-uz (MIT).

Free-text goods descriptions in Russian, each labeled with a 10-digit TN VED code
of the Republic of Uzbekistan (code list version 2022).
The task: given a description, return the correct 10-digit code.

## Files

| File | Rows | What it is |
|---|---|---|
| `data/dev.*` | {n['dev']} | tuning only |
| `data/correction.*` | {n['correction']} | the only allowed content of an expert-correction index |
| `data/test.*` | {n['test']} | final evaluation, run once per final system |
| `data/rewrites.*` | {n['rewrites']} | LLM rewrites of descriptions, linked to their originals |
| `data/excluded.*` | {n['excluded']} | pairs with codes outside the 2022 list |
| `reference/codes.*` | {ref_counts['codes']} | 2022 code list: code, names, unit, heading, chapter, section |
| `reference/notes.*` | {ref_counts['notes']} | official section and chapter notes (2022 PDF) |
| `reference/explanations_index.*` | {ref_counts[EXPL_INDEX]} | index of the explanations (level, key, name, length); texts not included (see License) |
| `predictions/<run_id>/` | {len(PRED_RUNS)} runs | codes and scores of the test runs and of the dev runs of the matched-set-size comparison, with config and metrics (no reasoning texts, no search results) |
| `analysis/{V1_NAME}.*` | {sc['v1_stored_outputs']['rows']} | stored outputs of the deployed v1 bot (2025), input of the v1 leak audit: run id (`result_msg`), row, time, clean/leaky flag, `pair_id`, gold code, returned codes in order |
| `analysis/{B8_NAME}.*` | {sc['b8_leak_flags']['rows']} | B8 (LLM + web search) leak flags per test item: code leak, text leak, site group (`tariff only` / `record` / `other` / `none`), gold pages per site type; no URLs, domains or page texts |
| `docs/` | - | data cleaning report, split report, reference README, split hashes (`SPLIT_HASHES.md`, `split_hashes.json`) |

Every table comes as UTF-8 CSV and as JSONL. Codes are strings (leading zeros kept).

Split columns: `pair_id`, `group_id`, `code`, `chapter`, `heading`, `subheading`, `text`,
`n_chars`, `n_rows` (raw rows merged into this pair), `sources` and `first_row` (source file and row),
`maybe_truncated`, `code_in_text`, `source_group` (`declarations` or `ozon`).

Splits together: {len(split_rows)} pairs, {n_codes} codes, {n_chapters} chapters.
By source: declarations {src.get('declarations', 0)}, ozon {src.get('ozon', 0)}.

## Data statement

- **Source:** Excel files provided by a client in the customs sector of Uzbekistan (the data owner).
  Most pairs (`declarations`) are goods descriptions in the style of customs declarations.
  A small part (`ozon`) are product titles from the Ozon marketplace.
  Source files are renamed `file_NN` (the original names are not released).
- **Collection period:** April to June 2025.
- **Annotation:** the 10-digit codes come from the client's records: codes assigned
  by its expert team or historical declaration data. The exact labeling process per row is not known.
- **Language:** Russian (`ru`). Some texts contain Latin-script brand and model names.
- **Code list:** TN VED of the Republic of Uzbekistan, version 2022
  (approved by Presidential Resolution ПП-460 of 28.12.2022, in force from 1 January 2023).
  Source PDF: https://customs.uz/public/docfiles/1703156077.pdf
  A new edition (Presidential Resolution ПП-181 of 14.05.2025) took effect on 20 May 2025, inside the
  collection period. All evaluation pairs have codes of the 2022 list; the edition each declaration used is not known.
- **Anonymization:** names of sole traders were replaced with `ИП [ФИО]`.
  Vehicle identification numbers (VIN) were replaced with `[VIN]`; in the release, engine, chassis and
  body numbers are also replaced with `[ENGINE]` / `[CHASSIS]` (the evaluated texts kept them).
  A text's own code was removed from the text. Company and brand names are kept.
  See `PRIVACY_CHECK.md` for a regex re-check of the released texts.
- **Permission:** the data owner gave written permission to use the data for evaluation and to publish descriptions from them and the system code with the paper.

## How the splits were made

- Pool: raw pairs only, after cleaning (`docs/DATA_REPORT.md`).
- Stratified by 2-digit chapter, random seed 42.
- A `group_id` (same text after case and punctuation removal) is always in one split.
- The SELF_LEARN rewrites are not in the pool. Each rewrite is linked to its original
  (`original_pair_id`, `original_split`). Originals by split: {dict(sorted(rw_split.items()))}.
- Pairs whose code is not in the 2022 list are not in the pool (`data/excluded.*`).
- Full details: `docs/SPLITS_REPORT.md`.

## Split hashes and item ids

The paper (Table 1) gives the hashes of the internal split files: the first 12 hex characters of
the SHA-256 of the CSV bytes (`split_hash` in each `predictions/<run_id>/config.json`).
The released files differ from the internal files only by the release masks (`[ENGINE]` / `[CHASSIS]`).
Ids, codes, all other columns and the row order are the same.

| Split | Rows | Internal hash (paper) | Released hash | Items with >= 1 mask |
|---|---|---|---|---|
{hash_rows}

The released `pair_id` is the internal `pair_id`. The predictions, `analysis/{V1_NAME}.*` and
`analysis/{B8_NAME}.*` use the same ids: join them to `data/<split>.*` on `pair_id`.
Checks per run: `docs/SPLIT_HASHES.md`.

## Known issues

- The SELF_LEARN rewrites were made by an LLM, not written by people.
  Do not put them in a retrieval index: they repeat the goods of the split items.
- {n['excluded']} pairs have codes outside the 2022 list and are excluded from the splits.
- {n_trunc} split texts may be cut off: raw texts pile up at 497-500 characters (`maybe_truncated`).
- Most codes occur once. Test codes are mostly unseen in dev and correction (see `docs/SPLITS_REPORT.md`).
- The explanation texts are not included (see License). The systems read them from a local file of the
  data owner, whose text matches the EAEU Explanatory Notes on the headings we checked.
  The texts are available from the Eurasian Economic Commission (see License).
  The chapter 39 explanation was cut at the Excel cell limit in that file;
  its end was restored from the EAEU text (`docs/REFERENCE_README.md`).
- Privacy patterns are broad. See `PRIVACY_CHECK.md` for the flagged row ids.

## License

Data: Creative Commons Attribution 4.0 International (CC BY 4.0).
The code list and notes are official documents of the 2022 nomenclature of Uzbekistan.
The explanation texts are not included. They match the Explanatory Notes to the Unified Commodity
Nomenclature of the EAEU (Recommendation of the EEC Board No. 21 of 7 November 2017, as amended;
https://eec.eaeunion.org/comission/department/catr/psn/). We have no licence to redistribute these texts.
`reference/explanations_index.*` lists their level, key, name and length only; get the texts from the EEC.

## Citation

The arXiv link and BibTeX will be added here when the paper is posted. Until then, please cite
Bobokhon Abdurakhmanov, "Valid Codes and Leaky Evaluations: LLM Customs Classification at the National Level" (preprint).

## Checksums

`CHECKSUMS.sha256` (check with `sha256sum -c CHECKSUMS.sha256`).
"""


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "docs").mkdir(parents=True)

    tables, internal, mask_stats = {}, {}, {}
    n_masked = 0
    for name in DATA_FILES:
        header, rows = read_csv(SPLITS / f"{name}.csv")
        check_codes(name, header, rows)
        internal[name] = [dict(r) for r in rows]
        st = {"items": 0, "masks": 0, "by_tag": Counter()}
        for r in rows:
            k_row = 0
            for col in TEXT_COLS & set(header):
                before = r[col] or ""
                r[col], k = mask_vehicle_ids(before)
                k_row += k
                for _, tag in VEHICLE_ID_PATTERNS:
                    st["by_tag"][tag] += r[col].count(tag) - before.count(tag)
            n_masked += k_row
            st["masks"] += k_row
            st["items"] += k_row > 0
        st["by_tag"] = dict(st["by_tag"])
        mask_stats[name] = st
        write_pair(name, OUT / "data", header, rows)
        tables[name] = (header, rows)

    ref_counts = {}
    for name in REF_FILES:
        header, rows = read_csv(REF / f"{name}.csv")
        check_codes(name, header, rows)
        write_pair(name, OUT / "reference", header, rows)
        ref_counts[name] = len(rows)
    header, rows = read_csv(REF / "explanations.csv")
    idx = [{"level": r["level"], "key": r["key"], "name": r["name"], "n_chars": len(r["text"] or "")} for r in rows]
    write_pair(EXPL_INDEX, OUT / "reference", ["level", "key", "name", "n_chars"], idx)
    ref_counts[EXPL_INDEX] = len(idx)

    n_pred = write_predictions(OUT / "predictions")
    v1_rows = v1_stored_rows()
    write_v1_stored(OUT / "analysis", v1_rows)
    b8_rows = b8_leak_rows()
    write_b8_flags(OUT / "analysis", b8_rows)
    sc = split_checks(tables, internal, mask_stats, v1_rows, b8_rows)
    (OUT / "docs" / "split_hashes.json").write_text(json.dumps(sc, indent=1, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    (OUT / "docs" / "SPLIT_HASHES.md").write_text(split_hash_doc(sc), encoding="utf-8")
    shutil.copy(ROOT / "processed" / "DATA_REPORT.md", OUT / "docs" / "DATA_REPORT.md")
    shutil.copy(SPLITS / "SPLITS_REPORT.md", OUT / "docs" / "SPLITS_REPORT.md")
    shutil.copy(REF / "README.md", OUT / "docs" / "REFERENCE_README.md")

    report, summary = privacy_check(tables, load_privacy_patterns())
    (OUT / "PRIVACY_CHECK.md").write_text(report + analysis_privacy_section(), encoding="utf-8")
    (OUT / "README.md").write_text(card(tables, ref_counts, sc), encoding="utf-8")

    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "CHECKSUMS.sha256")
    with (OUT / "CHECKSUMS.sha256").open("w", encoding="utf-8") as f:
        for p in files:
            f.write(f"{sha256(p)}  {p.relative_to(OUT).as_posix()}\n")

    print(f"release/ written: {len(files) + 1} files")
    print(f"vehicle engine/chassis numbers masked: {n_masked}")
    print(f"predictions: {len(PRED_RUNS)} runs, {n_pred} rows")
    print(f"analysis/{V1_NAME}: {len(v1_rows)} rows; analysis/{B8_NAME}: {len(b8_rows)} rows")
    print("split hashes (internal -> released, items with a mask):")
    for name, x in sc["splits"].items():
        print(f"  {name}: {x['internal_hash']} -> {x['released_hash']}, {x['items_with_mask']} items, "
              f"{x['masks']} masks, same bytes when unmasked: {x['reserialized_internal_equals_internal']}")
    for name in DATA_FILES:
        print(f"  data/{name}: {len(tables[name][1])} rows")
    for name in REF_FILES + [EXPL_INDEX]:
        print(f"  reference/{name}: {ref_counts[name]} rows")
    print("privacy re-check (matches, rows):")
    for cat, (m, r) in summary.items():
        print(f"  {cat}: {m}, {r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
