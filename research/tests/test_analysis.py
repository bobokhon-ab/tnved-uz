"""Tests for research/analysis (Phase F) on synthetic runs and data. No real data, no paid calls."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from research.analysis import _common as C
from research.common.schema import Prediction

try:
    from research.eval import metrics as _metrics
    HAVE_METRICS = all(hasattr(_metrics, n) for n in ("per_query", "bootstrap_ci", "paired_bootstrap", "mcnemar"))
except ImportError:
    HAVE_METRICS = False
needs_metrics = pytest.mark.skipif(not HAVE_METRICS, reason="research/eval/metrics.py (Phase B) is missing")

SPLIT_COLS = ["pair_id", "group_id", "code", "chapter", "heading", "subheading", "text", "n_chars", "n_rows",
              "sources", "first_row", "maybe_truncated", "code_in_text", "source_group"]
CODES = ["0101210000", "0101291000", "8471300000", "8471410000", "8517130000", "8517140000",
         "8539511010", "8539511014", "6110209900", "0201100000"]


def write_split(d: Path, name: str, rows: list[tuple[str, str, str]]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SPLIT_COLS)
        w.writeheader()
        for pid, code, text in rows:
            w.writerow({"pair_id": pid, "group_id": "g" + pid, "code": code, "chapter": code[:2],
                        "heading": code[:4], "subheading": code[:6], "text": text, "n_chars": len(text),
                        "n_rows": 1, "sources": "syn", "first_row": "", "maybe_truncated": "False",
                        "code_in_text": "False", "source_group": "declarations"})


def write_run(root: Path, run_id: str, split: str, preds: list[Prediction], system="sys_a", model="m1") -> Path:
    d = root / run_id
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"run_id": run_id, "system": system, "split": split,
                                               "system_config": {"model": model, "reasoning": None}}))
    (d / "predictions.jsonl").write_text("\n".join(p.to_json() for p in preds) + "\n", encoding="utf-8")
    return d


def make_pred(pid, codes, system="sys_a", lat=1.0, cost=0.01, error=None, extras=None, selected=None):
    return Prediction(pair_id=pid, system=system, ranked_codes=codes, selected_codes=selected, latency_s=lat,
                      cost_usd=cost, error=error, extras=extras or {})


@pytest.fixture
def world(tmp_path):
    """40 queries; run A hits 30, run B hits 20 (a subset of A's hits), run C misses pair 0 entirely."""
    splits, runs = tmp_path / "splits", tmp_path / "runs"
    gold = {f"p{i:02d}": CODES[i % len(CODES)] for i in range(40)}
    write_split(splits, "syn", [(pid, c, f"товар номер {pid} " * (1 + int(pid[1:]) % 4)) for pid, c in gold.items()])
    wrong = "7209169000"
    a = [make_pred(pid, [c, wrong] if i < 30 else [wrong], lat=1 + i % 3, cost=0.02)
         for i, (pid, c) in enumerate(gold.items())]
    b = [make_pred(pid, [wrong, c] if i < 20 else [wrong], lat=2.0, cost=0.01)
         for i, (pid, c) in enumerate(gold.items())]
    c_ = [p for p in a if p.pair_id != "p00"]
    ra = write_run(runs, "run_a", "syn", a, model="model-big")
    rb = write_run(runs, "run_b", "syn", b, model="model-small")
    rc = write_run(runs, "run_c", "syn", c_, model="model-mid")
    return {"splits": splits, "runs": runs, "gold": gold, "a": ra, "b": rb, "c": rc, "out": tmp_path / "out"}


# --------------------------------------------------------------------------- no metrics needed
def test_holm_matches_hand_computation():
    adj = C.holm([0.01, 0.04, 0.03, float("nan")])
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)  # monotone: max(0.04*1, 0.06)
    assert math.isnan(adj[3])


def test_write_table_csv_md_tex(tmp_path):
    df = pd.DataFrame({"name": ["a_b", "c&d"], "x": [0.12345, float("nan")], "n": [1200, 3]})
    p = C.write_table(df, tmp_path, "t", caption="Cap", label="tab:t", notes=["note 1"])
    tex = p["tex"].read_text()
    assert r"\toprule" in tex and r"\bottomrule" in tex and r"a\_b" in tex and r"c\&d" in tex
    assert "0.123" in p["md"].read_text() and "note 1" in p["md"].read_text()
    assert pd.read_csv(p["csv"])["n"].tolist() == [1200, 3]


def test_local_bootstrap_ci():
    m, lo, hi = C._bootstrap_ci_local([0, 1] * 50)
    assert m == 0.5 and lo < 0.5 < hi


def test_categorize_each_category():
    from research.analysis.errors import categorize
    valid = set(CODES)
    g = "8539511014"
    assert categorize(g, [g], None, valid) == "hit"
    assert categorize(g, [], "boom", valid) == "system_error"
    assert categorize(g, [], None, valid) == "empty_set"
    assert categorize(g, ["0101210000"], None, valid) == "wrong_chapter"
    assert categorize(g, ["8517130000"], None, valid) == "wrong_heading"
    assert categorize(g, ["8539210000"], None, valid) == "wrong_subheading"
    assert categorize(g, ["8539511010"], None, valid) == "wrong_national_valid"
    assert categorize(g, ["8539519009"], None, valid) == "wrong_national_not_in_2022"  # EAEU-style code


def test_flags_forbidden_permitted_candidates():
    from research.analysis.errors import flags
    f = flags("8539511014", ["8539511010"], {"forbidden": ["8539"], "permitted": ["8517"],
                                             "candidates": [{"code": "8539511014"}]}, set(CODES))
    assert f["gold_forbidden"] is True and f["gold_not_permitted"] is True and f["gold_in_candidates"] is True
    f2 = flags("8539511014", ["9999999999"], {}, set(CODES))
    assert f2["gold_forbidden"] is None and f2["any_invalid_code"] is True


def test_drift_compute():
    from research.analysis.drift import compute
    c22 = pd.DataFrame({"code": ["0101210000", "0101291000", "0207139900"],
                        "name": ["a", "b", "c"], "heading_name": ["Лошади:", "Лошади:", "Мясо:"],
                        "full_name": ["Лошади : чистопородные", "Лошади : прочие", "Мясо : прочие"],
                        "chapter": ["01", "01", "02"], "section": ["I", "I", "I"]})
    site = pd.DataFrame({"code": ["0101210000", "0101291000", "0207139901", "0207139909"],
                         "ZNAK_4": ["Лошади:", "Лошади:", "Мясо:", "Мясо:"],
                         "ZNAK_10": ["– – чистопородные", "– – убойные", "x", "y"]})
    splits = {"test": pd.DataFrame({"pair_id": ["t1", "t2"], "code": ["0207139900", "0101210000"]})}
    r = compute(c22, site, splits)
    s = r["summary"]
    assert (s["kept"], s["added"], s["removed"]) == (2, 2, 1)
    assert s["kept_name_same"] == 1 and s["kept_name_different"] == 1
    assert s["groups6_shared"] == 3 and s["removed_with_same6_in_site"] == 1
    assert s["test_pairs_gold_not_in_site"] == 1 and s["label_codes_in_2022_not_in_site"] == 1
    assert r["label_codes"]["site_codes_same6"].iloc[0] == "0207139901 0207139909"


def test_make_rewrite_splits(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("mrs", Path(__file__).resolve().parents[2] / "scripts" /
                                                  "make_rewrite_splits.py")
    mrs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mrs)
    sd = tmp_path / "s"
    write_split(sd, "test", [("o1", CODES[0], "сырой текст 1"), ("o2", CODES[1], "сырой текст 2")])
    write_split(sd, "dev", [("o3", CODES[2], "сырой текст 3")])
    write_split(sd, "correction", [])
    with (sd / "rewrites.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rewrite_pair_id", "original_pair_id", "original_split", "code", "word_overlap",
                    "rewrite_text", "original_text"])
        w.writerow(["r1", "o1", "test", CODES[0], "0.7", "чистый текст 1", "x"])
        w.writerow(["r3", "o3", "dev", CODES[2], "0.4", "чистый текст 3", "x"])
        w.writerow(["r9", "o9", "excluded", CODES[3], "0.4", "z", "x"])
    assert mrs.main(["--splits-dir", str(sd)]) == 0
    raw = pd.read_csv(sd / "rw_raw.csv", dtype=str)
    llm = pd.read_csv(sd / "rw_llm.csv", dtype=str)
    assert list(raw.columns) == SPLIT_COLS and list(llm.columns) == SPLIT_COLS
    assert raw["pair_id"].tolist() == ["rw_r1"] and llm["text"].tolist() == ["чистый текст 1"]
    assert raw["text"].tolist() == ["сырой текст 1"] and raw["code"].tolist() == llm["code"].tolist()
    assert mrs.main(["--splits-dir", str(sd), "--originals", "all"]) == 0
    assert sorted(pd.read_csv(sd / "rw_llm.csv", dtype=str)["pair_id"]) == ["rw_r1", "rw_r3"]


def test_leakage_tables(tmp_path):
    from research.analysis import leakage
    rows = []
    # clean run 100: p1 (has rewrite) miss, p2 hit; leaky run 200 (before 06-13): p1 hit, p2 hit
    for msg, time, leak, pid, hit in [(100, "2025-06-01 10:00:00", "clean", "p1", "False"),
                                      (100, "2025-06-01 10:00:00", "clean", "p2", "True"),
                                      (200, "2025-06-12 10:00:00", "leaky", "p1", "True"),
                                      (200, "2025-06-12 10:00:00", "leaky", "p2", "True"),
                                      (300, "2025-06-20 10:00:00", "leaky", "", "False")]:
        rows.append({"result_msg": msg, "file": "f", "row": 1, "time": time, "leak": leak, "pair_id": pid,
                     "split": "test" if pid else "", "true_code": "8000000002" if not pid else CODES[0],
                     "n_codes": 1, "hit": hit, "rank": "", "codes": CODES[0], "text": "t"})
    pp = tmp_path / "pred.csv"
    pd.DataFrame(rows).to_csv(pp, index=False)
    rw = tmp_path / "rw.csv"
    pd.DataFrame([{"rewrite_pair_id": "r1", "original_pair_id": "p1", "original_split": "test",
                   "code": CODES[0], "word_overlap": "0.5", "rewrite_text": "x", "original_text": "y"}]).to_csv(rw, index=False)
    out = tmp_path / "out"
    assert leakage.main(["--predictions", str(pp), "--rewrites", str(rw), "--out", str(out)]) == 0
    t = pd.read_csv(out / "leakage.csv").set_index("group")
    assert t.loc["clean, pool pairs", "hit_pairs"] == pytest.approx(0.5)
    assert t.loc["leaky, pool pairs, rewrite in index", "hit_pairs"] == pytest.approx(1.0)
    assert t.loc["leaky, rows not linked to a pool pair", "rows"] == 1
    pr = pd.read_csv(out / "leakage_paired.csv").set_index("pairs")
    assert pr.loc["with rewrite", "n"] == 1 and pr.loc["with rewrite", "diff"] == pytest.approx(1.0)
    assert (out / "leakage_paper.tex").read_text().count(r"\midrule") == 1


def test_latency_cost_runs_and_v1(world):
    from research.analysis import latency_cost
    out = world["out"] / "lc"
    assert latency_cost.main([str(world["a"]), str(world["b"]), "--splits-dir", str(world["splits"]),
                              "--out", str(out)]) == 0
    df = pd.read_csv(out / "latency_cost.csv").set_index("run")
    assert df.loc["run_a", "n"] == 40 and df.loc["run_a", "cost_total"] == pytest.approx(0.8)
    assert df.loc["run_b", "latency_p50"] == pytest.approx(2.0)
    assert df.loc["run_a", "model"] == "model-big"


# --------------------------------------------------------------------------- need research.eval.metrics
@needs_metrics
def test_compare_intersection_and_signs(world):
    from research.analysis import compare
    out = world["out"] / "cmp"
    rc = compare.main([str(world["a"]), str(world["b"]), str(world["c"]), "--reference", str(world["a"]),
                       "--splits-dir", str(world["splits"]), "--out", str(out), "--tag", "t"])
    assert rc == 0
    df = pd.read_csv(out / "t.csv").set_index("run_id")
    assert (df["n"] == 39).all()                      # p00 missing in run_c -> intersection 39
    assert df.loc["run_c", "n_missing"] == 1
    assert df.loc["run_a", "hit"] == pytest.approx(29 / 39)
    assert df.loc["run_b", "hit"] == pytest.approx(19 / 39)
    assert df.loc["run_b", "d_hit"] == pytest.approx(-10 / 39)
    assert df.loc["run_b", "d_hit_hi"] < 0 and df.loc["run_b", "ref_only"] == 10 and df.loc["run_b", "run_only"] == 0
    assert df.loc["run_b", "hit_at_1"] == 0 and df.loc["run_b", "mrr"] == pytest.approx(0.5 * 19 / 39)
    assert df.loc["run_c", "d_hit"] == pytest.approx(0.0)
    assert (out / "t_paper.tex").exists()


@needs_metrics
def test_compare_rejects_mixed_splits(world):
    from research.analysis import compare
    write_split(world["splits"], "other", [("p00", CODES[0], "x")])
    d = write_run(world["runs"], "run_o", "other", [make_pred("p00", [CODES[0]])])
    assert compare.main([str(world["a"]), str(d), "--splits-dir", str(world["splits"]),
                         "--out", str(world["out"])]) == 2


@needs_metrics
def test_ablations_holm_and_a6(world):
    from research.analysis import ablations
    out = world["out"] / "abl"
    rc = ablations.main(["--full", str(world["a"]), "--ablation", f"A1={world['b']}", "--ablation",
                         f"A4={world['c']}", "--a6-from-full", "--splits-dir", str(world["splits"]),
                         "--out", str(out), "--tag", "t"])
    assert rc == 0
    df = pd.read_csv(out / "t.csv").set_index("ablation")
    assert df.loc["A1", "d_hit"] == pytest.approx(-10 / 40)
    assert df.loc["A4", "n"] == 39 and df.loc["A4", "d_hit"] == pytest.approx(0.0)
    assert df.loc["A6 k=1", "abl_hit"] == pytest.approx(30 / 40)   # gold is first in run_a's ranking
    assert math.isnan(df.loc["A6 k=1", "d_hit6"])
    assert (df["p_hit_holm"] >= df["p_hit"] - 1e-12).all()
    assert df.loc["A1", "description"].startswith("No notes")


@needs_metrics
def test_models_table(world):
    from research.analysis import models
    out = world["out"] / "mod"
    assert models.main([str(world["a"]), str(world["b"]), "--splits-dir", str(world["splits"]),
                        "--out", str(out), "--tag", "t"]) == 0
    df = pd.read_csv(out / "t.csv").set_index("run_id")
    assert df.loc["run_a", "model"] == "model-big" and df.loc["run_b", "model"] == "model-small"
    assert df["pareto"].tolist() == [True, True]      # a: better, b: cheaper
    assert (out / "t_scatter_data.csv").exists()


@needs_metrics
def test_raw_vs_rewritten(tmp_path):
    from research.analysis import raw_vs_rewritten as rvr
    sd, runs = tmp_path / "s", tmp_path / "runs"
    ids = [f"rw_r{i}" for i in range(20)]
    write_split(sd, "rw_raw", [(i, CODES[k % 10], "сырой " * (k + 1)) for k, i in enumerate(ids)])
    write_split(sd, "rw_llm", [(i, CODES[k % 10], "чистый") for k, i in enumerate(ids)])
    pd.DataFrame({"rewrite_pair_id": [i[3:] for i in ids], "original_pair_id": ids, "original_split": "test",
                  "code": [CODES[k % 10] for k in range(20)], "word_overlap": [0.3] * 10 + [0.9] * 10,
                  "rewrite_text": "x", "original_text": "y"}).to_csv(sd / "rewrites.csv", index=False)
    raw = [make_pred(i, [CODES[k % 10]] if k < 5 else ["7209169000"]) for k, i in enumerate(ids)]
    llm = [make_pred(i, [CODES[k % 10]] if k < 15 else ["7209169000"]) for k, i in enumerate(ids)]
    a = write_run(runs, "raw_run", "rw_raw", raw)
    b = write_run(runs, "llm_run", "rw_llm", llm)
    out = tmp_path / "out"
    assert rvr.main(["--raw", str(a), "--llm", str(b), "--splits-dir", str(sd), "--rewrites",
                     str(sd / "rewrites.csv"), "--out", str(out), "--tag", "t"]) == 0
    df = pd.read_csv(out / "t.csv").set_index("metric")
    assert df.loc["HitRate", "raw"] == pytest.approx(0.25) and df.loc["HitRate", "rewritten"] == pytest.approx(0.75)
    assert df.loc["HitRate", "diff"] == pytest.approx(0.5) and df.loc["HitRate", "rw_only"] == 10
    by = pd.read_csv(out / "t_by_group.csv").set_index("group")
    assert by.loc["overlap <0.5", "n"] == 10


@needs_metrics
def test_errors_categories_and_sample(world, tmp_path):
    from research.analysis import errors
    codes = pd.DataFrame({"code": CODES, "name": [f"name {c}" for c in CODES],
                          "chapter": [c[:2] for c in CODES], "section": ["I"] * 2 + ["XVI"] * 6 + ["XI", "XV"]})
    cp = tmp_path / "codes.csv"
    codes.to_csv(cp, index=False)
    out = world["out"] / "err"
    assert errors.main([str(world["b"]), "--splits-dir", str(world["splits"]), "--codes-2022", str(cp),
                        "--out", str(out), "--tag", "t", "--k", "3"]) == 0
    cat = pd.read_csv(out / "t_categories.csv").set_index("category")
    assert cat.loc["hit", "n"] == 20
    assert cat.loc[["wrong_chapter", "wrong_heading", "wrong_subheading", "wrong_national_valid",
                    "wrong_national_not_in_2022", "empty_set", "system_error"], "n"].sum() == 20
    s = pd.read_csv(out / "t_review_sample.csv", dtype=str)
    assert (s["text"].str.len() <= 300).all() and len(s) <= 3 * 7
    assert errors.main([str(world["b"]), "--splits-dir", str(world["splits"]), "--codes-2022", str(cp),
                        "--out", str(out), "--tag", "t2", "--k", "3"]) == 0
    assert pd.read_csv(out / "t2_review_sample.csv", dtype=str)["pair_id"].tolist() == s["pair_id"].tolist()
    st = pd.read_csv(out / "t_strata.csv")
    assert set(st["stratum"]) >= {"query length (chars)", "chapter", "section"}
    assert st[st["stratum"] == "chapter"]["n"].sum() == 40


# --------------------------------------------------------------------------- pre-flight additions (Dec 23)
def test_cost_info_uncached_and_live():
    p = make_pred("p1", [CODES[0]], cost=0.0, extras={"usage": {"cost_usd_uncached": 0.02, "n_cached": 3}})
    p.n_llm_calls = 3
    assert C.cost_info(p) == (pytest.approx(0.02), False)          # all from cache: cost known, latency not real
    p2 = make_pred("p2", [CODES[0]], cost=0.0195, extras={"usage": {"cost_usd_uncached": 0.02, "n_cached": 1}})
    p2.n_llm_calls = 3
    assert C.cost_info(p2) == (pytest.approx(0.02), True)          # only a tiny cached call (embedding)
    p3 = make_pred("p3", [CODES[0]], cost=0.0)
    p3.n_llm_calls = 2
    unc, live = C.cost_info(p3)                                    # old run, all cached: unknown
    assert math.isnan(unc) and not live
    assert C.cost_info(make_pred("p4", [CODES[0]], cost=0.0)) == (0.0, True)   # local system
    unc, live = C.cost_info(make_pred("p5", [CODES[0]], cost=0.0, extras={"stored_hit": True}))
    assert math.isnan(unc) and not live                            # stored v1 outputs


def test_latex_row_starting_with_bracket():
    tex = C.to_latex(pd.DataFrame({"a": ["[flag] x"], "b": [1]}))
    assert "{}[flag] x & 1" in tex


@needs_metrics
def test_compare_pairwise_keeps_full_rows(world):
    from research.analysis import compare
    out = world["out"] / "cmp_pw"
    assert compare.main([str(world["a"]), str(world["b"]), str(world["c"]), "--reference", str(world["a"]),
                         "--pairing", "pairwise", "--splits-dir", str(world["splits"]), "--out", str(out),
                         "--tag", "t"]) == 0
    df = pd.read_csv(out / "t.csv").set_index("run_id")
    assert df.loc["run_a", "n"] == 40 and df.loc["run_b", "n"] == 40 and df.loc["run_c", "n"] == 39
    assert df.loc["run_b", "d_hit"] == pytest.approx(-10 / 40)
    assert "n" in pd.read_csv(out / "t_paper.csv").columns


@needs_metrics
def test_ablations_a6_table(world):
    from research.analysis import ablations
    out = world["out"] / "abl_a6"
    assert ablations.main(["--full", str(world["a"]), "--a6-from-full", "--splits-dir", str(world["splits"]),
                           "--out", str(out), "--tag", "t"]) == 0
    a6 = pd.read_csv(out / "t_a6.csv").set_index("output")
    assert a6.loc["dynamic set", "hit"] == pytest.approx(30 / 40)
    assert set(a6.index) == {"dynamic set", "fixed k=1", "fixed k=3", "fixed k=5", "fixed k=10"}
    assert a6.loc["fixed k=1", "set_size_mean"] == pytest.approx(1.0)
    assert a6.loc["fixed k=10", "set_size_mean"] == pytest.approx(1.75)  # ranked lists have 1 or 2 codes
    assert (out / "t_a6_paper.tex").exists()


@needs_metrics
def test_ablation_description_from_cli(world):
    from research.analysis import ablations
    out = world["out"] / "abl_desc"
    assert ablations.main(["--full", str(world["a"]), "--ablation", f"A1={world['b']}=No examples",
                           "--splits-dir", str(world["splits"]), "--out", str(out), "--tag", "t"]) == 0
    assert pd.read_csv(out / "t.csv").set_index("ablation").loc["A1", "description"] == "No examples"


@needs_metrics
def test_raw_side_from_test_run(tmp_path):
    from research.analysis import raw_vs_rewritten as rvr
    sd, runs = tmp_path / "s", tmp_path / "runs"
    orig = [f"t{i}" for i in range(20)]
    ids = [f"rw_r{i}" for i in range(20)]
    texts = ["сырой " * (k + 1) for k in range(20)]
    write_split(sd, "test", [(o, CODES[k % 10], texts[k]) for k, o in enumerate(orig)] + [("t99", CODES[0], "x")])
    write_split(sd, "rw_raw", [(i, CODES[k % 10], texts[k]) for k, i in enumerate(ids)])
    write_split(sd, "rw_llm", [(i, CODES[k % 10], "чистый") for k, i in enumerate(ids)])
    pd.DataFrame({"rewrite_pair_id": [i[3:] for i in ids], "original_pair_id": orig, "original_split": "test",
                  "code": [CODES[k % 10] for k in range(20)], "word_overlap": [0.3] * 10 + [0.9] * 10,
                  "rewrite_text": "x", "original_text": "y"}).to_csv(sd / "rewrites.csv", index=False)
    test_preds = [make_pred(o, [CODES[k % 10]] if k < 5 else ["7209169000"]) for k, o in enumerate(orig)]
    test_preds.append(make_pred("t99", [CODES[0]]))
    llm = [make_pred(i, [CODES[k % 10]] if k < 15 else ["7209169000"]) for k, i in enumerate(ids)]
    a = write_run(runs, "test_run", "test", test_preds)
    b = write_run(runs, "llm_run", "rw_llm", llm)
    out = tmp_path / "out"
    assert rvr.main(["--raw", str(a), "--llm", str(b), "--splits-dir", str(sd), "--rewrites",
                     str(sd / "rewrites.csv"), "--out", str(out), "--tag", "t"]) == 0
    df = pd.read_csv(out / "t.csv").set_index("metric")
    assert df.loc["HitRate", "n"] == 20
    assert df.loc["HitRate", "raw"] == pytest.approx(0.25) and df.loc["HitRate", "rewritten"] == pytest.approx(0.75)
    # a changed text in rw_raw must stop the mapping
    write_split(sd, "rw_raw", [(i, CODES[k % 10], texts[k] + "!") for k, i in enumerate(ids)])
    assert rvr.main(["--raw", str(a), "--llm", str(b), "--splits-dir", str(sd), "--rewrites",
                     str(sd / "rewrites.csv"), "--out", str(out), "--tag", "t2"]) == 2


@needs_metrics
def test_errors_v2_stages(world, tmp_path):
    from research.analysis import errors
    splits, runs = world["splits"], world["runs"]
    gold = world["gold"]
    wrong = "7209169000"
    preds = []
    for i, (pid, c) in enumerate(gold.items()):
        h = c[:4]
        if i < 10:    # hit
            ex = {"candidate_headings": [h], "heading_scores": [[h, 0.9]], "beams": [{"heading": h, "codes": [[c, 0.9]]}]}
            preds.append(make_pred(pid, [c], extras=ex))
        elif i < 20:  # heading not in candidates
            ex = {"candidate_headings": ["7209"], "heading_scores": [["7209", 0.9]],
                  "beams": [{"heading": "7209", "codes": [[wrong, 0.9]]}]}
            preds.append(make_pred(pid, [wrong], extras=ex))
        elif i < 30:  # in candidates, not in beam
            ex = {"candidate_headings": ["7209", h], "heading_scores": [["7209", 0.9]],
                  "beams": [{"heading": "7209", "codes": [[wrong, 0.9]]}]}
            preds.append(make_pred(pid, [wrong], extras=ex))
        else:         # chosen in the beam, cut by the set
            ex = {"candidate_headings": ["7209", h], "heading_scores": [["7209", 0.9], [h, 0.1]],
                  "beams": [{"heading": "7209", "codes": [[wrong, 0.9]]}, {"heading": h, "codes": [[c, 0.1]]}]}
            preds.append(make_pred(pid, [wrong, c], selected=[wrong], extras=ex))
    r = write_run(runs, "run_v2", "syn", preds)
    codes = pd.DataFrame({"code": CODES + [wrong], "name": ["n"] * 11, "chapter": [c[:2] for c in CODES + [wrong]],
                          "section": ["I"] * 11})
    cp = tmp_path / "codes.csv"
    codes.to_csv(cp, index=False)
    out = world["out"] / "err_v2"
    assert errors.main([str(r), "--splits-dir", str(splits), "--codes-2022", str(cp), "--out", str(out),
                        "--tag", "t"]) == 0
    st = pd.read_csv(out / "t_v2_stages.csv").set_index("stage")["n"]
    assert st["heading_not_in_candidates"] == 10 and st["heading_not_in_beam"] == 10
    assert st["cut_by_dynamic_set"] == 10 and st["code_not_chosen_in_beam"] == 0
    assert st.sum() == 30  # = number of misses
