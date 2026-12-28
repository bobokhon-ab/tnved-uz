"""v1 correction-index leak: HitRate of the stored v1 outputs, clean vs leaky runs.

    uv run python -m research.analysis.leakage [--out DIR]

Reads processed/v1_outputs/predictions_all.csv (made by scripts/parse_v1_outputs.py; see REPORT.md there)
and processed/splits/rewrites.csv. Columns used: result_msg, time, leak, pair_id, split, true_code, hit.

- leak = "clean": result message before 2025-06-11 11:44:25 (correction index empty).
- leak = "leaky": after that time; the index held the 525 SELF_LEARN rewrites (rewrites of the raw pool rows).
- From 2025-06-13 12:31:04 more rows went into the index (placeholder-code rows, more SELF_LEARN copies,
  and later uploads), so the leaky period is split at that time.
- "rewrite in index" = a pool pair whose SELF_LEARN rewrite is in rewrites.csv.

Two levels:
- rows: every stored result row (the same pair can occur in many runs);
- pairs: one row per pair_id and group = the latest run (the main numbers; repeated runs do not inflate n).
Paired test: pairs with both a clean run and a leaky run while their rewrite was in the index.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.analysis._common import (
    MetricsMissing,
    bootstrap_ci,
    bootstrap_source,
    ci_str,
    get_metrics,
    out_dir,
    p_str,
    pp_str,
    write_table,
)
from research.common.paths import SPLITS, V1_OUTPUTS

POOL = ("dev", "correction", "test")
MORE_ROWS_TIME = "2025-06-13 12:31:04"


def load(pred_path: Path, rewrites_path: Path) -> pd.DataFrame:
    d = pd.read_csv(pred_path, dtype=str, keep_default_na=False)
    d = d[d["true_code"] != ""].copy()
    d["hit_f"] = d["hit"].map({"True": 1.0, "False": 0.0})
    d = d[d["hit_f"].notna()].copy()
    d["result_msg_i"] = pd.to_numeric(d["result_msg"], errors="coerce")
    rw = pd.read_csv(rewrites_path, dtype=str, keep_default_na=False)
    originals = set(rw["original_pair_id"])
    d["pool"] = d["split"].isin(POOL)
    d["has_rewrite"] = d["pair_id"].isin(originals) & d["pool"]
    d["period"] = np.where(d["leak"] == "clean", "clean",
                           np.where(d["time"] < MORE_ROWS_TIME, "leaky_a", "leaky_b"))
    return d


def groups(d: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    clean, leaky = d["leak"] == "clean", d["leak"] == "leaky"
    return [
        ("clean, all rows with a true code", clean),
        ("clean, pool pairs", clean & d["pool"]),
        ("clean, pool pairs that have a rewrite", clean & d["has_rewrite"]),
        ("leaky, all rows with a true code", leaky),
        ("leaky, pool pairs", leaky & d["pool"]),
        ("leaky, pool pairs, rewrite in index", leaky & d["has_rewrite"]),
        ("leaky, pool pairs, no rewrite", leaky & d["pool"] & ~d["has_rewrite"]),
        ("leaky, rows not linked to a pool pair", leaky & ~d["pool"]),
        ("leaky A (before 2025-06-13 12:31), rewrite in index", leaky & d["has_rewrite"] & (d["period"] == "leaky_a")),
        ("leaky B (from 2025-06-13 12:31), rewrite in index", leaky & d["has_rewrite"] & (d["period"] == "leaky_b")),
        ("leaky A, pool pairs, no rewrite", leaky & d["pool"] & ~d["has_rewrite"] & (d["period"] == "leaky_a")),
        ("leaky B, pool pairs, no rewrite", leaky & d["pool"] & ~d["has_rewrite"] & (d["period"] == "leaky_b")),
    ]


def latest_per_pair(sub: pd.DataFrame) -> pd.DataFrame:
    s = sub[sub["pair_id"] != ""]
    return s.sort_values("result_msg_i").groupby("pair_id", as_index=False).tail(1)


def table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, mask in groups(d):
        sub = d[mask]
        hm, hl, hh = bootstrap_ci(sub["hit_f"]) if len(sub) else (np.nan, np.nan, np.nan)
        pairs = latest_per_pair(sub)
        pm, pl, ph = bootstrap_ci(pairs["hit_f"]) if len(pairs) else (np.nan, np.nan, np.nan)
        rows.append({"group": name, "rows": len(sub), "runs": sub["result_msg"].nunique(),
                     "hit_rows": hm, "hit_rows_lo": hl, "hit_rows_hi": hh,
                     "pairs": len(pairs), "hit_pairs": pm, "hit_pairs_lo": pl, "hit_pairs_hi": ph})
    return pd.DataFrame(rows)


def _paired_local(a, b, n=10_000, seed=42):
    a, b = np.asarray(a, float), np.asarray(b, float)
    dlt = a - b
    rng = np.random.default_rng(seed)
    means = np.array([dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(n)])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return {"diff": float(dlt.mean()), "lo": float(np.quantile(means, 0.025)),
            "hi": float(np.quantile(means, 0.975)), "p": float(p)}


def _mcnemar_local(a, b):
    from scipy.stats import binomtest
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_only": n01, "b_only": n10, "p": float(p)}


def by_run(d: pd.DataFrame) -> pd.DataFrame:
    """HitRate per stored run, split by whether the pool pair has a SELF_LEARN rewrite."""
    p = d[d["pool"]]
    rows = []
    for msg, g in p.groupby("result_msg_i"):
        r = {"result_msg": int(msg), "time": g["time"].iloc[0], "leak": g["leak"].iloc[0], "rows": len(g)}
        for flag, name in ((True, "with_rewrite"), (False, "no_rewrite")):
            s = g[g["has_rewrite"] == flag]["hit_f"]
            r[f"n_{name}"] = len(s)
            r[f"hit_{name}"] = float(s.mean()) if len(s) else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def paired(d: pd.DataFrame, has_rewrite: bool = True) -> dict:
    """Latest leaky run vs latest clean run of the same pool pair (pairs with / without a rewrite)."""
    sel = d["has_rewrite"] if has_rewrite else (d["pool"] & ~d["has_rewrite"])
    c = latest_per_pair(d[(d["leak"] == "clean") & sel]).set_index("pair_id")["hit_f"]
    lk = latest_per_pair(d[(d["leak"] == "leaky") & sel]).set_index("pair_id")["hit_f"]
    ids = sorted(set(c.index) & set(lk.index))
    if not ids:
        return {"pairs": "with rewrite" if has_rewrite else "no rewrite", "n": 0}
    a, b = lk.loc[ids].to_numpy(), c.loc[ids].to_numpy()
    try:
        from research.analysis._common import mcnemar_test, paired_test
        get_metrics()
        t, mc, src = paired_test(a, b), mcnemar_test(a > 0, b > 0), "research.eval.metrics"
    except MetricsMissing:
        t, mc, src = _paired_local(a, b), _mcnemar_local(a > 0, b > 0), "local (metrics.py missing)"
    return {"pairs": "with rewrite" if has_rewrite else "no rewrite", "n": len(ids), "clean": float(b.mean()), "leaky": float(a.mean()), "diff": t["diff"], "lo": t["lo"],
            "hi": t["hi"], "p_boot": t["p"], "leaky_only": mc["a_only"], "clean_only": mc["b_only"],
            "mcnemar_p": mc["p"], "source": src}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--predictions", default=str(V1_OUTPUTS / "predictions_all.csv"))
    ap.add_argument("--rewrites", default=str(SPLITS / "rewrites.csv"))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    d = load(Path(a.predictions), Path(a.rewrites))
    t = table(d)
    prs = [paired(d, True), paired(d, False)]
    br = by_run(d)
    unlinked = d[(d["leak"] == "leaky") & ~d["pool"]]["true_code"].value_counts().head(3)
    o = out_dir("leakage", a.out)
    notes = [f"Source: {a.predictions}. Rows with a true code: {len(d):,}.",
             "Clean = before the correction index was filled (2025-06-11 11:44:25). "
             "Pairs level = latest run per pair_id in each group.",
             f"95% CI: bootstrap of the mean, 10,000 resamples, seed 42 ({bootstrap_source()}). "
             "Row-level CIs ignore repeated runs of the same pair; use the pair level.",
             "Most frequent true codes of leaky rows not linked to a pool pair: "
             + ", ".join(f"{k} ({v})" for k, v in unlinked.items()) + "."]
    for pr in prs:
        if pr.get("n"):
            notes.append(f"Paired, pool pairs {pr['pairs']} (same {pr['n']} pairs, latest clean vs latest leaky run): "
                         f"clean {pr['clean']:.3f}, leaky {pr['leaky']:.3f}, Δ {pp_str(pr['diff'], pr['lo'], pr['hi'])} pp, "
                         f"bootstrap p {p_str(pr['p_boot'])}, McNemar p {p_str(pr['mcnemar_p'])} "
                         f"(leaky only {pr['leaky_only']}, clean only {pr['clean_only']}; {pr['source']}).")
    lc = br[br["leak"] == "clean"].sort_values("result_msg").tail(1)
    if len(lc):
        r = lc.iloc[0]
        notes.append(f"Selection check: in the last clean run ({r['time']}), HitRate is {r['hit_with_rewrite']:.3f} on "
                     f"pool pairs with a SELF_LEARN rewrite (n={r['n_with_rewrite']}) and {r['hit_no_rewrite']:.3f} on "
                     f"pairs without one (n={r['n_no_rewrite']}); see leakage_by_run.csv. If the rewrites were made "
                     "for missed rows, the 'with rewrite' clean HitRate is low by selection, and its Δ overstates the leak.")
    write_table(t, o, "leakage", caption="v1 stored outputs: HitRate with and without leaked rows in the index",
                notes=notes)
    pv = pd.DataFrame({"Group": t["group"], "Pairs": t["pairs"],
                       "HitRate [95% CI]": [ci_str(m, lo, hi) for m, lo, hi in
                                            zip(t["hit_pairs"], t["hit_pairs_lo"], t["hit_pairs_hi"])],
                       "Rows": t["rows"], "HitRate (rows)": t["hit_rows"]})
    keep = [0, 1, 4, 5, 6]
    write_table(pv.iloc[keep], o, "leakage_paper", caption="Correction-index leak in the deployed v1 (stored outputs)",
                label="tab:v1_leak", notes=notes)
    pd.DataFrame(prs).to_csv(o / "leakage_paired.csv", index=False, encoding="utf-8")
    write_table(br, o, "leakage_by_run", caption="v1 stored runs: HitRate on pool pairs with / without a SELF_LEARN rewrite")
    for _, r in t.iterrows():
        print(f"{r['group']}: pairs {r['pairs']} HitRate {ci_str(r['hit_pairs'], r['hit_pairs_lo'], r['hit_pairs_hi'])}"
              f" | rows {r['rows']} HitRate {r['hit_rows']:.3f}")
    for n in notes[4:]:
        print(n)
    print(f"wrote {o}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
