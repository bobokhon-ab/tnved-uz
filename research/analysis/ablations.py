"""Ablation table A1–A6: delta vs the full system with paired CIs, p-values and Holm correction.

    uv run python -m research.analysis.ablations --full RUN_FULL \
        --ablation A1=RUN[=DESCRIPTION] --ablation A2=RUN ... [--a6-from-full] [--tag test] [--out DIR]

- DESCRIPTION is optional. Without it the row gets the default text for its ID (plan section 5, written for
  the v1 node pipeline). For v2 ablations give the text, e.g. --ablation "A1=v2_nonotes_test=No notes or explanations".

- Δ = ablation − full, on the pair_ids that both runs predicted (n per row).
- Metrics: HitRate (dynamic-k), hit at 4 and 6 digits, MRR.
- p: paired bootstrap (10,000 resamples, seed 42) and McNemar on hit.
- Holm correction across all ablation rows, separately for each p-value column.
- --a6-from-full adds A6 rows (k = 1, 3, 5, 10) from the full run itself: HitRate = Hit@k of its ranked list,
  and writes a separate fixed-k table <stem>_a6 (Hit@k and set size vs the dynamic set, Holm over the k rows).
  This is valid only if ranked_codes is the ranking before the dynamic-k cut (true for v2: the selected
  set is a prefix of ranked_codes). No new runs are needed.
- Paper IDs: the paper calls the fixed-k rows (A6 here) "A5". The default IDs below come from the v1 plan;
  the paper's A1-A4 are given on the command line with their own descriptions.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from research.analysis._common import (
    MetricsMissing,
    as_float,
    bootstrap_ci,
    ci_str,
    holm,
    load_run,
    mcnemar_test,
    out_dir,
    p_str,
    paired_test,
    per_query,
    pp_str,
    write_table,
)

DESCRIPTIONS = {
    "A1": "No notes filtering (skip Node 2)",
    "A2": "No explanations filtering (skip Node 3)",
    "A3": "No conflict resolution (skip Node 4)",
    "A4": "No expert-correction index",
    "A5": "No query normalization (Node 1)",
    "A6": "Fixed-k output instead of dynamic-k",
}
METRICS = [("hit", "HitRate"), ("hit4", "4-digit"), ("hit6", "6-digit"), ("rr", "MRR")]
A6_K = (1, 3, 5, 10)


def ablation_row(name: str, desc: str, full: pd.DataFrame, abl: pd.DataFrame,
                 abl_hit_col: str = "hit") -> dict:
    ids = sorted(set(full.index) & set(abl.index))
    if not ids:
        raise ValueError(f"{name}: no common pair_ids with the full run")
    f, b = full.loc[ids], abl.loc[ids]
    row = {"ablation": name, "description": desc, "n": len(ids),
           "full_hit": float(as_float(f["hit"]).mean()), "abl_hit": float(as_float(b[abl_hit_col]).mean())}
    for col, _ in METRICS:
        bcol = abl_hit_col if col == "hit" else col
        # A6 rows derived from the full run: only the hit column changes; other deltas are not defined
        if col not in f or bcol not in b or (abl_hit_col != "hit" and col != "hit"):
            row.update({f"d_{col}": np.nan, f"d_{col}_lo": np.nan, f"d_{col}_hi": np.nan, f"p_{col}": np.nan})
            continue
        t = paired_test(as_float(b[bcol]), as_float(f[col]))
        row.update({f"d_{col}": t["diff"], f"d_{col}_lo": t["lo"], f"d_{col}_hi": t["hi"], f"p_{col}": t["p"]})
    mc = mcnemar_test(as_float(b[abl_hit_col]) > 0, as_float(f["hit"]) > 0)
    row.update({"mcnemar_p": mc["p"], "abl_only": mc["a_only"], "full_only": mc["b_only"]})
    return row


def build_table(full_pq: pd.DataFrame, ablations: list[tuple], a6_from_full: bool = False) -> pd.DataFrame:
    """ablations: (name, per_query df, hit column[, description])."""
    rows = []
    for item in ablations:
        name, pq, col = item[:3]
        desc = item[3] if len(item) > 3 and item[3] else DESCRIPTIONS.get(name[:2].upper(), "")
        rows.append(ablation_row(name, desc, full_pq, pq, col))
    if a6_from_full:
        for k in A6_K:
            col = f"hit_at_{k}"
            if col in full_pq:
                rows.append(ablation_row(f"A6 k={k}", f"Fixed k={k} (Hit@{k} of the full run)", full_pq, full_pq, col))
    df = pd.DataFrame(rows)
    for col in [f"p_{c}" for c, _ in METRICS] + ["mcnemar_p"]:
        df[f"{col}_holm"] = holm(df[col].tolist())
    return df


def a6_table(full_pq: pd.DataFrame, ks=A6_K) -> pd.DataFrame:
    """Fixed-k output (Hit@k of the ranked list) vs the dynamic set of the same run, on the same rows."""
    hit = as_float(full_pq["hit"])
    m, lo, hi = bootstrap_ci(hit)
    ss = pd.to_numeric(full_pq["set_size"], errors="coerce")
    rows = [{"output": "dynamic set", "k": np.nan, "n": len(full_pq), "hit": m, "hit_lo": lo, "hit_hi": hi,
             "set_size_mean": float(ss.mean()), "set_size_median": float(ss.median()),
             "d_hit": np.nan, "d_hit_lo": np.nan, "d_hit_hi": np.nan, "p_hit": np.nan, "mcnemar_p": np.nan,
             "fixed_only": 0, "dynamic_only": 0}]
    n_ranked = full_pq["n_ranked"] if "n_ranked" in full_pq else None
    for k in ks:
        col = f"hit_at_{k}"
        if col not in full_pq:
            continue
        x = as_float(full_pq[col])
        m, lo, hi = bootstrap_ci(x)
        t = paired_test(x, hit)
        mc = mcnemar_test(x > 0, hit > 0)
        size = (np.minimum(k, as_float(n_ranked)) if n_ranked is not None else np.full(len(x), float(k)))
        rows.append({"output": f"fixed k={k}", "k": k, "n": len(x), "hit": m, "hit_lo": lo, "hit_hi": hi,
                     "set_size_mean": float(np.mean(size)), "set_size_median": float(np.median(size)),
                     "d_hit": t["diff"], "d_hit_lo": t["lo"], "d_hit_hi": t["hi"], "p_hit": t["p"],
                     "mcnemar_p": mc["p"], "fixed_only": mc["a_only"], "dynamic_only": mc["b_only"]})
    df = pd.DataFrame(rows)
    df["p_hit_holm"] = holm(df["p_hit"].tolist())
    df["mcnemar_p_holm"] = holm(df["mcnemar_p"].tolist())
    return df


def a6_paper_view(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Output": df["output"], "n": df["n"], "Mean |S|": df["set_size_mean"],
        "HitRate [95% CI]": [ci_str(m, lo, hi) for m, lo, hi in zip(df["hit"], df["hit_lo"], df["hit_hi"])],
        "Δ vs dynamic pp [CI]": [pp_str(d, lo, hi) for d, lo, hi in zip(df["d_hit"], df["d_hit_lo"], df["d_hit_hi"])],
        "p (McNemar, Holm)": [p_str(p) for p in df["mcnemar_p_holm"]],
    })


def paper_view(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "ID": df["ablation"], "Change": df["description"], "n": df["n"], "HitRate": df["abl_hit"],
        "ΔHit pp [CI]": [pp_str(d, lo, hi) for d, lo, hi in zip(df["d_hit"], df["d_hit_lo"], df["d_hit_hi"])],
        "p (Holm)": [p_str(p) for p in df["p_hit_holm"]],
        "Δ6-dig pp [CI]": [pp_str(d, lo, hi) for d, lo, hi in zip(df["d_hit6"], df["d_hit6_lo"], df["d_hit6_hi"])],
        "ΔMRR [CI]": [pp_str(d, lo, hi) for d, lo, hi in zip(df["d_rr"], df["d_rr_lo"], df["d_rr_hi"])],
    })


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--full", required=True, help="run of the full system")
    ap.add_argument("--ablation", action="append", default=[],
                    help="NAME=RUN[=DESCRIPTION], e.g. A1=v2_noA1_test='No notes or explanations'")
    ap.add_argument("--a6-from-full", action="store_true", help="add A6 k=1,5,10 rows from the full run")
    ap.add_argument("--split")
    ap.add_argument("--splits-dir")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if not a.ablation and not a.a6_from_full:
        ap.error("give at least one --ablation NAME=RUN or --a6-from-full")
    try:
        full = load_run(a.full, a.split, a.splits_dir)
        full_pq = per_query(full)
        full_pq["n_ranked"] = full_pq.index.map({p.pair_id: len(p.ranked_codes) for p in full.preds})
        abls = []
        for item in a.ablation:
            if "=" not in item:
                ap.error(f"--ablation expects NAME=RUN[=DESCRIPTION], got {item!r}")
            name, run_arg, *rest = item.split("=", 2)
            r = load_run(run_arg, a.split, a.splits_dir)
            if r.split != full.split:
                print(f"ERROR: {name} uses split {r.split}, full uses {full.split}", file=sys.stderr)
                return 2
            abls.append((name.strip(), per_query(r), "hit", rest[0].strip() if rest else ""))
        df = build_table(full_pq, abls, a.a6_from_full)
    except MetricsMissing as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    d = out_dir("ablations", a.out)
    stem = a.tag or f"ablations_{full.split}"
    notes = [f"Full system run: {full.run_id} (split {full.split}). Δ = ablation − full, in percentage points.",
             "Paired bootstrap 10,000 resamples, seed 42; McNemar on hit; Holm correction across the rows.",
             "MRR deltas are also shown ×100."]
    if a.a6_from_full:
        notes.append("A6 k rows come from the full run's ranked list (Hit@k); valid only if ranked_codes is pre-cut.")
        a6 = a6_table(full_pq)
        a6_notes = [f"Full system run: {full.run_id} (split {full.split}), n = {len(full_pq)}.",
                    "Fixed k = the first k codes of ranked_codes (before the dynamic cut); dynamic set = selected_codes.",
                    "Δ = fixed − dynamic, percentage points. Paired bootstrap 10,000 resamples, seed 42; "
                    "McNemar on hit; Holm over the k rows."]
        write_table(a6, d, stem + "_a6", caption=f"Fixed-k vs dynamic set ({full.split})", notes=a6_notes)
        write_table(a6_paper_view(a6), d, stem + "_a6_paper", caption=f"Fixed-k output vs the dynamic set ({full.split})",
                    label=f"tab:a6_{full.split}", digits={"Mean |S|": 1}, notes=a6_notes)
    write_table(df, d, stem, caption=f"Ablations on {full.split}", notes=notes)
    write_table(paper_view(df), d, stem + "_paper", caption=f"Ablations of the full system ({full.split})",
                label=f"tab:ablations_{full.split}", notes=notes)
    print(f"wrote {d / stem}.csv (+ .md, .tex, _paper.*)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
