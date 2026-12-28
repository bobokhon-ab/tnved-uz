"""Model comparison: the same system with different models (taken from config.json).

    uv run python -m research.analysis.models RUN_A RUN_B ... [--reference RUN_A] [--model-key llm.model]
        [--label RUN=LABEL] [--tag test] [--out DIR]

Table: accuracy vs cost vs latency on the common pair_ids, paired tests vs the reference run,
and a Pareto flag (no other run is both cheaper and more accurate).
Scatter plot cost/query vs HitRate (png + pdf) if matplotlib is installed; the plot data is always written.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from research.analysis._common import (
    MetricsMissing,
    ci_str,
    cost_info,
    load_run,
    out_dir,
    p_str,
    parse_labels,
    pp_str,
    write_table,
)
from research.analysis.compare import compare_runs


def _reasoning(flat: dict) -> str:
    vals = []
    for k, v in flat.items():
        if "reasoning" in k.split(".")[-1].lower() and v not in (None, "", False):
            vals.append(f"{k.split('.')[-1]}={v}")
    return "; ".join(vals)


def pareto(cost: np.ndarray, acc: np.ndarray) -> list[bool]:
    out = []
    for i in range(len(cost)):
        dominated = any((cost[j] <= cost[i] and acc[j] >= acc[i]) and (cost[j] < cost[i] or acc[j] > acc[i])
                        for j in range(len(cost)) if j != i)
        out.append(not dominated)
    return out


def scatter(df: pd.DataFrame, d, stem: str) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    x, y = df["cost_per_query"].to_numpy(), df["hit"].to_numpy()
    yerr = np.vstack([y - df["hit_lo"].to_numpy(), df["hit_hi"].to_numpy() - y])
    ax.errorbar(x, y, yerr=yerr, fmt="o", color="#257de0", ecolor="#84b9f3", elinewidth=1.5, capsize=0,
                ms=6, mec="#ffffff", mew=1.5)  # one series: no legend; points are direct-labeled
    for xi, yi, lab in zip(x, y, df["model"]):
        ax.annotate(str(lab), (xi, yi), textcoords="offset points", xytext=(5, 3), fontsize=7, color="#191919")
    if np.all(x > 0):
        ax.set_xscale("log")
    ax.set_xlabel("Cost per query, USD", color="#666666")
    ax.set_ylabel("HitRate (95% CI)", color="#666666")
    ax.tick_params(colors="#666666", labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = d / f"{stem}_scatter.{ext}"
        fig.savefig(p, dpi=200)
        paths.append(str(p))
    plt.close(fig)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--reference")
    ap.add_argument("--model-key", help="dotted key in config.json (default: every *model key, joined)")
    ap.add_argument("--label", action="append", help="RUN_ID=LABEL (replaces the model name in the table)")
    ap.add_argument("--split")
    ap.add_argument("--splits-dir")
    ap.add_argument("--tag")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        runs = [load_run(r, a.split, a.splits_dir) for r in a.runs]
        if len({r.split for r in runs}) > 1:
            print("ERROR: runs use different splits", file=sys.stderr)
            return 2
        systems = {r.system for r in runs}
        ref_idx = 0
        if a.reference:
            ref_id = load_run(a.reference, a.split, a.splits_dir).run_id
            ref_idx = [r.run_id for r in runs].index(ref_id)
        labels = parse_labels(a.label)
        df, ids = compare_runs(runs, ref_idx)
    except MetricsMissing as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    df.insert(1, "model", [labels.get(r.run_id) or r.model(a.model_key) or r.run_id for r in runs])
    df.insert(2, "reasoning", [_reasoning(r.flat) for r in runs])
    id_set = set(ids)
    info = [[(p, *cost_info(p)) for p in r.preds if p.pair_id in id_set] for r in runs]
    # latency over live rows only (a cache hit returns in ~0 s); cost uncached (cache hits at full price)
    lat = [pd.Series([p.latency_s for p, _, live in rows if live], dtype=float) for rows in info]
    df["latency_mean"] = [s.mean() for s in lat]
    df["cost_total_common"] = [float(np.nansum([c for _, c, _ in rows])) for rows in info]
    df["pareto"] = pareto(df["cost_per_query"].to_numpy(float), df["hit"].to_numpy(float))
    d = out_dir("models", a.out)
    stem = a.tag or f"models_{runs[0].split}"
    notes = [f"Split {runs[0].split}; common pair_ids n = {len(ids)}; reference: {runs[ref_idx].run_id}.",
             "Δ = model − reference (paired bootstrap, McNemar p). Pareto: no other run is cheaper and more accurate.",
             "Cost: uncached cost per query (cache hits at full price; prices are dated in llm.py). "
             "Latency: live rows only (n_latency); rows mostly served from the response cache are left out."]
    if len(systems) > 1:
        notes.append(f"WARNING: runs come from different systems: {sorted(systems)}.")
        print(f"WARNING: different systems: {sorted(systems)}", file=sys.stderr)
    write_table(df, d, stem, caption=f"Model comparison on {runs[0].split}", notes=notes)
    pv = pd.DataFrame({
        "Model": df["model"],
        "HitRate [95% CI]": [ci_str(m, lo, hi) for m, lo, hi in zip(df["hit"], df["hit_lo"], df["hit_hi"])],
        "6-dig": df["hit6"], "MRR": df["mrr"], "$/q": df["cost_per_query"],
        "mean s": df["latency_mean"], "p95 s": df["latency_p95"],
        "ΔHit pp [CI]": [pp_str(x, lo, hi) for x, lo, hi in zip(df["d_hit"], df["d_hit_lo"], df["d_hit_hi"])],
        "p": [p_str(p) for p in df["mcnemar_p"]],
    })
    write_table(pv, d, stem + "_paper", caption=f"Same system, different models ({runs[0].split}, n={len(ids)})",
                label=f"tab:models_{runs[0].split}", digits={"$/q": 4, "mean s": 1, "p95 s": 1}, notes=notes)
    df[["model", "cost_per_query", "hit", "hit_lo", "hit_hi", "latency_p50", "pareto"]].to_csv(
        d / f"{stem}_scatter_data.csv", index=False, encoding="utf-8")
    plots = scatter(df, d, stem)
    if not plots:
        print("matplotlib is not installed: scatter plot skipped (plot data written to *_scatter_data.csv)")
    print(f"wrote {d / stem}.csv (+ .md, .tex, _paper.*){' and plots' if plots else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
