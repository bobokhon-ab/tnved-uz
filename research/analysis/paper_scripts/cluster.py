"""File-level cluster bootstrap for the paired differences v2 - X on the test split.

Free, local, reads saved predictions only.

    PYTHONPATH=. PYTHONHASHSEED=0 uv run python runs/_analysis/cluster/cluster.py

Item-level CI: research.analysis._common.paired_test (same call as research/analysis/compare.py,
10,000 resamples, seed 42). Paper tables show X - v2; this script shows v2 - X (sign flipped).
Cluster CI: resample whole source files with replacement (10,000 resamples, seed 42), statistic =
sum of item differences in the drawn files / number of items in the drawn files; percentile interval.
Cluster of an item = file of its first source row (test.csv first_row). 25 test items were merged from
rows of 2-3 files; they stay in the file of their first row.
Extra checks: cluster-robust (CR1) SE with a t(G-1) interval, because 14 files are few for a
percentile cluster bootstrap; leave-one-file-out (drop each file once; min and max of the difference).
Writes cluster.csv, cluster.md, cluster.json in this folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from research.analysis._common import as_float, load_run, paired_test, per_query

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "runs" / "_analysis" / "cluster"  # outputs stay with the run data
SPL = ROOT / "processed" / "splits"
N_BOOT, SEED = 10_000, 42

V2 = "v2_noex_test"
OTHERS = [  # (label, run_id, paper source of the item-level CI)
    ("v2 + expert corrections (A2)", "v2_ex_test", "main_paper.csv / ablations test.md"),
    ("B8 Sonnet + web search", "b8_exa_test", "main_paper.csv"),
    ("B7 Sonnet alone", "b7_sonnet56_test", "main_paper.csv"),
    ("B5 hybrid + DeepSeek", "b5_dsflash_test", "main_paper.csv"),
    ("B9 LLM + code list (Sonnet)", "b9_codelist_test", "controls.csv"),
    ("B9sh LLM + code list (Sonnet step 1, Haiku step 2)", "b9sh_codelist_test", "compare/controls_b9sh_paper.csv"),
    ("B9h LLM + code list (Haiku)", "b9h_codelist_test", "controls.csv"),
    ("B10 flat selection", "b10_flat_test", "controls.csv"),
    ("v1 rebuilt", "v1_mini_test", "main_paper.csv"),
    ("B6 v1 stored (n=714)", "b6_v1_stored_test", "main_paper.csv"),
    ("B4 hybrid bge-m3 + rerank", "b4_rerank_bgem3_test", "main_paper.csv"),
    ("B3 hybrid te3l", "b3_hybrid_te3l_test", "main_paper.csv"),
    ("B3 hybrid bge-m3", "b3_hybrid_bgem3_test", "main_paper.csv"),
    ("B2 dense te3l", "b2_te3l_test", "main_paper.csv"),
    ("B2 dense bge-m3", "b2_bgem3_test", "main_paper.csv"),
    ("B1 BM25", "b1_bm25_test", "main_paper.csv"),
    ("A1 no notes/explanations", "a1_nonotes_test", "ablations test.md"),
    ("A3 Haiku for analysis", "a3_haikuanalysis_test", "ablations test.md"),
    ("A4 beam 1", "a4_beam1_test", "ablations test.md"),
]
METRICS = {"hit": "HitRate", "hit_at_1": "Hit@1"}


def cluster_boot(d: np.ndarray, files: np.ndarray, n=N_BOOT, seed=SEED) -> dict:
    """Percentile CI of the pooled mean of d when whole files are resampled with replacement."""
    uf, inv = np.unique(files, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(uf))
    c = np.bincount(inv, minlength=len(uf)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uf), size=(n, len(uf)))
    means = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    loo = [(s.sum() - s[i]) / (c.sum() - c[i]) for i in range(len(uf))]
    # cluster-robust (CR1) standard error with a t(G-1) interval: a check for few clusters
    g, th = len(uf), d.mean()
    e = np.bincount(inv, weights=d - th, minlength=g)
    se = float(np.sqrt(g / (g - 1) * np.sum(e ** 2)) / len(d))
    tq = float(stats.t.ppf(0.975, g - 1))
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "n_files": int(len(uf)),
            "crse_lo": float(th - tq * se), "crse_hi": float(th + tq * se),
            "p_boot": float(min(1.0, (np.sum(np.abs(means - d.mean()) >= abs(d.mean())) + 1) / (n + 1))),
            "loo_min": float(min(loo)), "loo_max": float(max(loo))}


def rewrite_subset(test: pd.DataFrame) -> list[str]:
    """Test pair_ids with a SELF_LEARN rewrite: same mapping as runs/_analysis/paper_ana/compute.py."""
    rw = pd.read_csv(SPL / "rw_raw.csv", dtype=str, keep_default_na=False)
    by_text: dict[str, list[str]] = {}
    for pid, txt in zip(test.pair_id, test.text):
        by_text.setdefault(txt, []).append(pid)
    return sorted({by_text[t][0] for t in rw.text if len(by_text.get(t, [])) == 1})


def main() -> None:
    test = pd.read_csv(SPL / "test.csv", dtype=str, keep_default_na=False)
    file_of = dict(zip(test.pair_id, test.first_row.str.split("#").str[0]))
    per_file = test.first_row.str.split("#").str[0].value_counts().sort_index()
    any_file = sorted({f.strip() for s in test.sources for f in s.split(";")})

    v2 = per_query(load_run(V2))
    rows = []

    def add(label, run_id, src, ids, other_pq, subset="all"):
        ref, sub = v2.loc[ids], other_pq.loc[ids]
        f = np.array([file_of[i] for i in ids])
        for m, mname in METRICS.items():
            a, b = as_float(ref[m]), as_float(sub[m])
            it = paired_test(a, b)
            cl = cluster_boot(a - b, f)
            rows.append({
                "comparison": f"v2 - {label}", "run_id": run_id, "subset": subset, "metric": mname,
                "n": len(ids), "n_files": cl["n_files"], "diff": it["diff"],
                "item_lo": it["lo"], "item_hi": it["hi"], "cluster_lo": cl["lo"], "cluster_hi": cl["hi"],
                "width_ratio": (cl["hi"] - cl["lo"]) / (it["hi"] - it["lo"]),
                "item_excl0": bool(it["lo"] > 0 or it["hi"] < 0),
                "cluster_excl0": bool(cl["lo"] > 0 or cl["hi"] < 0),
                "crse_t_lo": cl["crse_lo"], "crse_t_hi": cl["crse_hi"],
                "crse_excl0": bool(cl["crse_lo"] > 0 or cl["crse_hi"] < 0),
                "cluster_p": cl["p_boot"], "loo_min": cl["loo_min"], "loo_max": cl["loo_max"],
                "paper_src": src})

    cache = {}
    for label, rid, src in OTHERS:
        pq = cache[rid] = per_query(load_run(rid))
        ids = sorted(set(v2.index) & set(pq.index))
        add(label, rid, src, ids, pq)
    sub = rewrite_subset(test)
    rest = sorted(set(test.pair_id) - set(sub))
    add("v1 rebuilt", "v1_mini_test", "paper_ana.json rw_subset.v1.v2_minus_sub", sub, cache["v1_mini_test"],
        f"rewrite items ({len(sub)})")
    add("v1 rebuilt", "v1_mini_test", "paper_ana.json rw_subset.v1.v2_minus_rest", rest, cache["v1_mini_test"],
        f"other items ({len(rest)})")

    df = pd.DataFrame(rows)
    df.to_csv(HERE / "cluster.csv", index=False)
    info = {"n_items": len(test), "n_files_first_row": int(len(per_file)),
            "items_per_file": {k: int(v) for k, v in per_file.items()},
            "files_named_in_sources": any_file,
            "multi_file_items": int(test.sources.str.contains(";").sum()),
            "subset_files": {"rewrite": int(len({file_of[i] for i in sub})),
                             "other": int(len({file_of[i] for i in rest}))},
            "method": __doc__,
            "rows": df.to_dict(orient="records")}
    (HERE / "cluster.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))

    def pp(x):
        return f"{100 * x:+.1f}"

    lines = ["# v2 minus X: item-level vs file-level cluster bootstrap (test)", "",
             f"- Test items: {len(test)}. Source files (file of the first source row): {len(per_file)}.",
             "- Items per file: " + ", ".join(f"{k.replace('.xlsx', '')} {v}" for k, v in per_file.items()) + ".",
             f"- {info['multi_file_items']} items merge rows of 2-3 files; they count in the file of their first row. "
             f"Files named in sources: {len(any_file)}.",
             "- Δ = v2 − X in points. Item CI: paired bootstrap (compare.py). Cluster CI: resample whole files "
             "(10,000, seed 42, percentile). CR1-t: cluster-robust SE, t with files−1 df. LOO: range of Δ when each file is dropped once.",
             "- Paper shows X − v2; item CIs here are the paper CIs with the sign flipped.", ""]
    for mname in METRICS.values():
        lines += [f"## {mname}", "",
                  "| v2 − X | subset | n | files | Δ pp | item 95% CI | cluster 95% CI | width × | cluster excl. 0 | CR1-t 95% CI | LOO range |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in df[df.metric == mname].iterrows():
            lines.append(f"| {r.comparison[5:]} | {r.subset} | {r.n} | {r.n_files} | {pp(r['diff'])} | "
                         f"[{pp(r.item_lo)}, {pp(r.item_hi)}] | [{pp(r.cluster_lo)}, {pp(r.cluster_hi)}] | "
                         f"{r.width_ratio:.2f} | {'yes' if r.cluster_excl0 else '**no**'} | "
                         f"[{pp(r.crse_t_lo)}, {pp(r.crse_t_hi)}]{'' if r.crse_excl0 else ' (0 in)'} | "
                         f"[{pp(r.loo_min)}, {pp(r.loo_max)}] |")
        lines.append("")
    (HERE / "cluster.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
