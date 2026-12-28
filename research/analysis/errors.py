"""Error analysis of one run (plan 5.6).

    uv run python -m research.analysis.errors RUN [--k 5] [--tag NAME] [--out DIR]

Miss categories (each miss gets one, first match wins; prefixes compared over the returned set):
    system_error         Prediction.error is set and nothing was returned
    empty_set            nothing returned, no error (over-filtering)
    wrong_chapter        no returned code shares the 2-digit chapter
    wrong_heading        right chapter, no returned code shares the 4-digit heading
    wrong_subheading     right heading (4), wrong 6-digit subheading
    wrong_national       right 6 digits, wrong 10 digits (national subdivision). Split by whether the
                         6-digit-matching returned codes are in the 2022 Uzbek list: if not, the system
                         probably gave an EAEU or other foreign code.
Extra flags on every query (not exclusive):
    gold_forbidden       extras has a forbidden/excluded set and a forbidden item is a prefix of gold
    gold_not_permitted   extras has a permitted/allowed set and no permitted item is a prefix of gold
    gold_in_candidates   extras has a candidate list (retrieval output) and gold is in it
    any_invalid_code     a returned code is not in the 2022 code list
v2 flags (only when the prediction logs them in extras):
    gold_heading_in_candidates   gold 4-digit heading is in extras["candidate_headings"]
    gold_heading_top1            gold heading is the first of extras["heading_scores"]
    gold_heading_in_beam         gold heading is one of the beam headings (extras["beams"][i]["heading"])
    gold_in_beam_codes           the LLM scored the gold code in some beam (extras["beams"][i]["codes"])
v2 stage of each miss (table <stem>_v2_stages): the first step that lost the gold code:
    heading_not_in_candidates -> heading_not_in_beam -> code_not_chosen_in_beam -> cut_by_dynamic_set
Strata: hit by query length bin, source group, chapter and section (with n and 95% CI).
Sample: K misses per category (seed 42) for manual review; texts cut to 300 characters.
"""
from __future__ import annotations

import argparse
import random
import sys

import numpy as np
import pandas as pd

from research.analysis._common import (
    MetricsMissing,
    as_float,
    bootstrap_ci,
    load_codes_2022,
    load_run,
    out_dir,
    per_query,
    write_table,
)
from research.common.schema import clean_codes

CATEGORIES = ["system_error", "empty_set", "wrong_chapter", "wrong_heading", "wrong_subheading",
              "wrong_national_valid", "wrong_national_not_in_2022"]
FORBIDDEN_KEYS = ("forbidden", "forbidden_codes", "excluded", "excluded_codes", "rejected", "rejected_codes",
                  "final_forbidden")   # final_*: v1 rebuild (union of notes and explanations filters)
PERMITTED_KEYS = ("permitted", "permitted_codes", "allowed", "allowed_codes", "final_permitted")
V2_STAGES = ["heading_not_in_candidates", "heading_not_in_beam", "code_not_chosen_in_beam", "cut_by_dynamic_set",
             "other"]
CANDIDATE_KEYS = ("candidates", "candidate_codes", "retrieved", "retrieved_codes")
LEN_BINS = [0, 50, 100, 200, 350, 500, 10**9]
LEN_LABELS = ["<50", "50–99", "100–199", "200–349", "350–499", "≥500"]


def categorize(gold: str, returned: list[str], error: str | None, valid: set[str]) -> str:
    """Category of one prediction ("hit" when gold is returned)."""
    if gold in returned:
        return "hit"
    if not returned:
        return "system_error" if error else "empty_set"
    pref = {n: {c[:n] for c in returned} for n in (2, 4, 6)}
    if gold[:2] not in pref[2]:
        return "wrong_chapter"
    if gold[:4] not in pref[4]:
        return "wrong_heading"
    if gold[:6] not in pref[6]:
        return "wrong_subheading"
    same6 = [c for c in returned if c[:6] == gold[:6]]
    return "wrong_national_valid" if any(c in valid for c in same6) else "wrong_national_not_in_2022"


def _codes_from(extras: dict, keys: tuple[str, ...]) -> list[str] | None:
    """Codes or code prefixes (2–10 digits) under any of the keys; None if no key is present."""
    found = None
    for k in keys:
        v = extras.get(k) if isinstance(extras, dict) else None
        if v is None:
            continue
        found = found or []
        items = v.values() if isinstance(v, dict) else (v if isinstance(v, (list, tuple, set)) else [v])
        for it in items:
            if isinstance(it, dict):
                it = it.get("code", "")
            s = "".join(ch for ch in str(it) if ch.isdigit())
            if 2 <= len(s) <= 10:
                found.append(s)
    return found


def _first_items(v) -> list[str]:
    """['8708', ...] from a list of codes or of [code, score] pairs."""
    out = []
    for it in v or []:
        x = it[0] if isinstance(it, (list, tuple)) and it else (it.get("code") if isinstance(it, dict) else it)
        out.append("".join(ch for ch in str(x) if ch.isdigit()))
    return out


def v2_flags(gold: str, extras: dict) -> dict:
    """Where the v2 pipeline kept or lost the gold code (None when the extras key is missing)."""
    ex = extras if isinstance(extras, dict) else {}
    h = gold[:4]
    cand = ex.get("candidate_headings")
    scores = ex.get("heading_scores")
    beams = ex.get("beams") if isinstance(ex.get("beams"), list) else None
    beam_heads = [str(b.get("heading", "")) for b in beams or [] if isinstance(b, dict)]
    beam_codes = {c for b in beams or [] if isinstance(b, dict) for c in _first_items(b.get("codes"))}
    return {
        "gold_heading_in_candidates": None if cand is None else h in {str(x)[:4] for x in cand},
        "gold_heading_top1": None if not scores else _first_items(scores)[0][:4] == h,
        "gold_heading_in_beam": None if beams is None else h in beam_heads,
        "gold_in_beam_codes": None if beams is None else gold in beam_codes,
    }


def v2_stage(category: str, f: dict) -> str | None:
    """First v2 step that lost the gold code (misses only); None if the run has no v2 extras."""
    if category == "hit" or f.get("gold_heading_in_beam") is None:
        return None
    if f.get("gold_heading_in_candidates") is False:
        return "heading_not_in_candidates"
    if not f["gold_heading_in_beam"]:
        return "heading_not_in_beam"
    if not f["gold_in_beam_codes"]:
        return "code_not_chosen_in_beam"
    return "cut_by_dynamic_set" if category not in ("system_error", "empty_set") else "other"


def flags(gold: str, returned: list[str], extras: dict, valid: set[str]) -> dict:
    fb = _codes_from(extras, FORBIDDEN_KEYS)
    pm = _codes_from(extras, PERMITTED_KEYS)
    cd = _codes_from(extras, CANDIDATE_KEYS)
    out = {
        "gold_forbidden": None if fb is None else any(gold.startswith(x) for x in fb),
        "gold_not_permitted": None if pm is None else not any(gold.startswith(x) for x in pm),
        "gold_in_candidates": None if cd is None else gold in set(cd),
        "any_invalid_code": any(c not in valid for c in returned),
        "n_invalid_codes": sum(c not in valid for c in returned),
    }
    out.update(v2_flags(gold, extras))
    return out


ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}


def roman_key(s: str) -> int:
    vals = [ROMAN.get(ch, 0) for ch in str(s)]
    return sum(-v if i + 1 < len(vals) and v < vals[i + 1] else v for i, v in enumerate(vals)) or 999


def strat(df: pd.DataFrame, col: str, name: str, order: list | None = None) -> pd.DataFrame:
    rows = []
    groups = order if order is not None else sorted(df[col].dropna().unique(), key=str)
    for g in groups:
        sub = df[df[col] == g]
        if not len(sub):
            continue
        m, lo, hi = bootstrap_ci(as_float(sub["hit"]))
        rows.append({"stratum": name, "group": str(g), "n": len(sub), "hit": m, "hit_lo": lo, "hit_hi": hi,
                     "hit6": float(as_float(sub["hit6"]).mean()), "hit4": float(as_float(sub["hit4"]).mean()),
                     "set_size_mean": float(pd.to_numeric(sub["set_size"], errors="coerce").mean())})
    return pd.DataFrame(rows)


def analyse(run, codes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    valid = set(codes["code"])
    pq = per_query(run)
    preds = {p.pair_id: p for p in run.preds}
    sdf = run.split_df.set_index("pair_id")
    rows = []
    for pid in pq.index:
        p, g = preds[pid], run.gold[pid]
        ret = clean_codes(p.returned)
        r = {"pair_id": pid, "category": categorize(g, ret, p.error, valid)}
        r.update(flags(g, ret, p.extras or {}, valid))
        r["v2_stage"] = v2_stage(r["category"], r)
        rows.append(r)
    cat = pd.DataFrame(rows).set_index("pair_id")
    df = pq.join(cat)
    text = sdf["text"].reindex(df.index).fillna("")
    df["text"] = text
    df["n_chars"] = text.str.len()
    df["len_bin"] = pd.cut(df["n_chars"], LEN_BINS, labels=LEN_LABELS, right=False).astype(str)
    df["chapter"] = df["gold"].str[:2]
    sec = dict(zip(codes["chapter"], codes["section"]))
    df["section"] = df["chapter"].map(sec).fillna("?")
    df["source_group"] = sdf["source_group"].reindex(df.index).fillna("") if "source_group" in sdf else ""
    # category table
    n, misses = len(df), int((df["category"] != "hit").sum())
    crow = []
    for c in ["hit"] + CATEGORIES:
        k = int((df["category"] == c).sum())
        crow.append({"category": c, "n": k, "share_all": k / n if n else np.nan,
                     "share_misses": (k / misses if misses else np.nan) if c != "hit" else np.nan})
    for f in ("gold_forbidden", "gold_not_permitted", "gold_in_candidates", "any_invalid_code",
              "gold_heading_in_candidates", "gold_heading_top1", "gold_heading_in_beam", "gold_in_beam_codes"):
        known = df[f].dropna()
        if len(known):
            miss_known = df.loc[df["category"] != "hit", f].dropna()
            crow.append({"category": f"[flag] {f}", "n": int(known.astype(bool).sum()),
                         "share_all": float(known.astype(bool).mean()),
                         "share_misses": float(miss_known.astype(bool).mean()) if len(miss_known) else np.nan})
    ctab = pd.DataFrame(crow)
    st = pd.concat([
        strat(df, "len_bin", "query length (chars)", LEN_LABELS),
        strat(df, "source_group", "source group"),
        strat(df, "section", "section", sorted(df["section"].dropna().unique(), key=roman_key)),
        strat(df, "chapter", "chapter"),
    ], ignore_index=True)
    return df, ctab, st


def v2_stage_table(df: pd.DataFrame) -> pd.DataFrame:
    """Misses by the v2 step that lost the gold code; empty if the run has no v2 extras."""
    known = df["v2_stage"].dropna() if "v2_stage" in df else pd.Series(dtype=str)
    if not len(known):
        return pd.DataFrame()
    n, misses = len(df), int((df["category"] != "hit").sum())
    return pd.DataFrame([{"stage": s, "n": int((known == s).sum()), "share_all": (known == s).sum() / n,
                          "share_misses": (known == s).sum() / misses if misses else np.nan} for s in V2_STAGES])


def sample(df: pd.DataFrame, codes: pd.DataFrame, run, k: int, seed: int = 42) -> pd.DataFrame:
    names = dict(zip(codes["code"], codes["name"]))
    preds = {p.pair_id: p for p in run.preds}
    rng = random.Random(seed)
    rows = []
    for c in CATEGORIES:
        ids = sorted(df.index[df["category"] == c])
        for pid in rng.sample(ids, min(k, len(ids))):
            r = df.loc[pid]
            ret = clean_codes(preds[pid].returned)[:5]
            rows.append({"category": c, "pair_id": pid, "chapter": r["chapter"], "gold": r["gold"],
                         "gold_name": str(names.get(r["gold"], ""))[:150],
                         "returned_top5": " ".join(ret),
                         "returned_top5_names": " | ".join(str(names.get(x, "?"))[:60] for x in ret),
                         "set_size": r["set_size"], "v2_stage": r.get("v2_stage") or "",
                         "error": preds[pid].error or "",
                         "text": str(r["text"])[:300], "review_label": "", "review_note": ""})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--k", type=int, default=5, help="examples per category in the review sample")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split")
    ap.add_argument("--splits-dir")
    ap.add_argument("--codes-2022")
    ap.add_argument("--tag")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        run = load_run(a.run, a.split, a.splits_dir)
        codes = load_codes_2022(a.codes_2022)
        df, ctab, st = analyse(run, codes)
    except MetricsMissing as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    d = out_dir("errors", a.out)
    stem = a.tag or f"errors_{run.run_id}"
    notes = [f"Run {run.run_id} (system {run.system}, split {run.split}); n = {len(df)} predicted pairs "
             f"({run.n_missing} split pairs without a prediction are not included).",
             "Categories use the returned set (dynamic-k). wrong_national_not_in_2022: the 6-digit-matching "
             "returned codes are not in the 2022 Uzbek list (likely EAEU or other national codes).",
             "[flag] rows: share_all = share of queries where the flag could be checked and is true; "
             "share_misses = the same among misses. Flags appear only if the system logs the sets in extras."]
    write_table(ctab, d, stem + "_categories", caption=f"Error categories ({run.system}, {run.split})",
                label=f"tab:errors_{run.split}", digits={"n": 0}, notes=notes)
    write_table(st, d, stem + "_strata", caption="HitRate by stratum", notes=notes)
    v2s = v2_stage_table(df)
    if len(v2s):
        write_table(v2s, d, stem + "_v2_stages", caption=f"Where v2 lost the gold code ({run.split})",
                    label=f"tab:v2_stages_{run.split}", digits={"n": 0},
                    notes=notes[:1] + ["Each miss gets the first v2 step that lost the gold code: gold heading "
                                       "not among candidate headings; not among the beam headings; gold code not "
                                       "scored by the LLM in its heading; scored but cut by the dynamic set."])
        print(v2s.to_string(index=False))
    sample(df, codes, run, a.k, a.seed).to_csv(d / f"{stem}_review_sample.csv", index=False, encoding="utf-8")
    cols = ["pair_id", "gold", "category", "hit", "hit2", "hit4", "hit6", "set_size", "chapter", "section",
            "len_bin", "source_group", "gold_forbidden", "gold_not_permitted", "gold_in_candidates",
            "any_invalid_code", "n_invalid_codes", "gold_heading_in_candidates", "gold_heading_top1",
            "gold_heading_in_beam", "gold_in_beam_codes", "v2_stage"]
    df[[c for c in cols if c in df.columns]].to_csv(d / f"{stem}_per_query.csv", index=False, encoding="utf-8")
    print(ctab.to_string(index=False))
    print(f"wrote {d / stem}_*.csv (+ .md, .tex)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
