"""Latency and cost per query for each run, plus the deployed v1 bot latency (2025).

    uv run python -m research.analysis.latency_cost [RUN ...] [--no-v1] [--tag NAME] [--out DIR]

Per run (from predictions.jsonl, all predicted pairs of the run):
- cost per query (mean, p50, p95) and total, UNCACHED: a cache hit is counted at its full price
  (extras["usage"]["cost_usd_uncached"], see _common.cost_info). cost_paid_* = money spent in this run.
- latency mean / p50 / p95 / max (seconds) over live rows only (rows where >= 90% of the API cost was paid now;
  a cache hit returns in ~0 s). n_live = rows behind the latency numbers.
- tokens and calls per query, errors, n_cost_unknown (old runs without the uncached field).
Per-node timings: mean seconds per node if a prediction logs extras["node_timings"] (or "timings") as a dict.
v1 deployed: processed/v1_outputs/latency_queries.csv (typed query -> first answer, seconds) and
latency_excel.csv (Excel run, seconds per row). Telegram timestamps have 1 s resolution.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from research.analysis._common import cost_info, load_run, out_dir, q, write_table
from research.common.paths import V1_OUTPUTS

TIMING_KEYS = ("node_timings", "timings", "node_latency", "node_latency_s")  # v2: timings; v1: node_latency_s


def run_row(run) -> tuple[dict, dict]:
    info = [cost_info(p) for p in run.preds]
    live = np.array([lv for _, lv in info], dtype=bool)
    lat_all = np.array([p.latency_s for p in run.preds], dtype=float)
    lat = lat_all[live] if len(lat_all) else lat_all
    if len(lat) and np.all(lat == 0):
        lat = lat[:0]  # no timing logged (stored outputs): unknown, not 0 s
    paid = np.array([p.cost_usd for p in run.preds], dtype=float)
    unc = np.array([c for c, _ in info], dtype=float)
    known = unc[~np.isnan(unc)]
    row = {"run": run.run_id, "system": run.system, "model": run.model(), "split": run.split, "n": len(run.preds),
           "n_live": int(len(lat)),
           "latency_mean": float(lat.mean()) if len(lat) else np.nan, "latency_p50": q(lat, 50),
           "latency_p95": q(lat, 95), "latency_max": float(lat.max()) if len(lat) else np.nan,
           "cost_mean": float(known.mean()) if len(known) else np.nan, "cost_p50": q(known, 50),
           "cost_p95": q(known, 95), "cost_total": float(known.sum()), "n_cost_unknown": int(np.isnan(unc).sum()),
           "cost_paid_mean": float(paid.mean()) if len(paid) else np.nan, "cost_paid_total": float(paid.sum()),
           "tokens_in_mean": float(np.mean([p.tokens_in for p in run.preds])) if run.preds else np.nan,
           "tokens_out_mean": float(np.mean([p.tokens_out for p in run.preds])) if run.preds else np.nan,
           "llm_calls_mean": float(np.mean([p.n_llm_calls for p in run.preds])) if run.preds else np.nan,
           "search_calls_mean": float(np.mean([p.n_search_calls for p in run.preds])) if run.preds else np.nan,
           "errors": sum(p.error is not None for p in run.preds)}
    nodes: dict[str, list[float]] = {}
    for p, (_, is_live) in zip(run.preds, info):
        if not is_live:
            continue  # node times of cached calls are ~0 s
        ex = p.extras or {}
        t = next((ex[k] for k in TIMING_KEYS if isinstance(ex.get(k), dict)), None)
        for k, v in (t or {}).items():
            try:
                nodes.setdefault(str(k), []).append(float(v))
            except (TypeError, ValueError):
                pass
    node_rows = {k: {"run": run.run_id, "node": k, "n": len(v), "mean_s": float(np.mean(v)),
                     "p50_s": q(v, 50), "p95_s": q(v, 95)} for k, v in nodes.items()}
    return row, node_rows


def v1_rows() -> list[dict]:
    rows = []
    qp, xp = V1_OUTPUTS / "latency_queries.csv", V1_OUTPUTS / "latency_excel.csv"
    if qp.exists():
        s = pd.to_numeric(pd.read_csv(qp, dtype=str)["seconds"], errors="coerce").dropna().to_numpy()
        rows.append({"run": "v1 deployed (typed queries, s per query)", "system": "v1 bot 2025", "n": len(s),
                     "latency_mean": float(s.mean()), "latency_p50": q(s, 50), "latency_p95": q(s, 95),
                     "latency_max": float(s.max())})
    if xp.exists():
        x = pd.read_csv(xp, dtype=str)
        s = pd.to_numeric(x["sec_per_row"], errors="coerce").dropna().to_numpy()
        rows.append({"run": "v1 deployed (Excel runs, s per row)", "system": "v1 bot 2025", "n": len(s),
                     "latency_mean": float(s.mean()), "latency_p50": q(s, 50), "latency_p95": q(s, 95),
                     "latency_max": float(s.max())})
        secs = pd.to_numeric(x["seconds"], errors="coerce")
        rws = pd.to_numeric(x["rows"], errors="coerce")
        ok = secs.notna() & rws.notna() & (rws > 0)
        if ok.any():
            rows.append({"run": "v1 deployed (Excel, all rows pooled: total s / total rows)", "system": "v1 bot 2025",
                         "n": int(rws[ok].sum()), "latency_mean": float(secs[ok].sum() / rws[ok].sum())})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--no-v1", action="store_true", help="leave out the deployed v1 rows")
    ap.add_argument("--split")
    ap.add_argument("--splits-dir")
    ap.add_argument("--tag", default="latency_cost")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rows, nodes = [], []
    try:
        for r in a.runs:
            row, nr = run_row(load_run(r, a.split, a.splits_dir))
            rows.append(row)
            nodes += list(nr.values())
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if not a.no_v1:
        rows += v1_rows()
    if not rows:
        print("nothing to report: give runs or drop --no-v1", file=sys.stderr)
        return 2
    df = pd.DataFrame(rows)
    d = out_dir("latency_cost", a.out)
    notes = ["Run rows: all predicted pairs of each run. Cost = uncached cost (cache hits at full price); "
             "cost_paid = money spent in this run. Latency = wall time of predict over live rows (n_live): "
             "rows mostly served from the response cache are left out.",
             "v1 rows: deployed Telegram bot, April–June 2025, from message timestamps (1 s resolution); "
             "not comparable one-to-one with run latency (queue, network, Telegram)."]
    write_table(df, d, a.tag, caption="Latency (s) and cost (USD) per query", label="tab:latency_cost",
                digits={"cost_mean": 5, "cost_p50": 5, "cost_p95": 5, "cost_total": 3, "cost_paid_mean": 5,
                        "cost_paid_total": 3, "latency_mean": 1,
                        "latency_p50": 1, "latency_p95": 1, "latency_max": 1, "tokens_in_mean": 0,
                        "tokens_out_mean": 0, "llm_calls_mean": 2, "search_calls_mean": 2},
                notes=notes,
                tex_columns=[c for c in ("run", "n", "n_live", "latency_mean", "latency_p50", "latency_p95",
                                         "cost_mean") if c in df.columns])
    if nodes:
        write_table(pd.DataFrame(nodes), d, a.tag + "_nodes", caption="Per-node latency (s)", notes=notes)
    unknown = df[df.get("n_cost_unknown", pd.Series(0, index=df.index)).fillna(0) > 0]
    for _, r in unknown.iterrows():
        print(f"WARNING: {r['run']}: uncached cost unknown for {int(r['n_cost_unknown'])} rows "
              "(stored outputs, or a run older than the usage field with all calls cached); "
              "cost_mean uses the other rows.", file=sys.stderr)
    print(df[[c for c in ("run", "n", "n_live", "latency_mean", "latency_p50", "latency_p95", "cost_mean",
                          "cost_paid_mean", "n_cost_unknown") if c in df]]
          .to_string(index=False))
    print(f"wrote {d / a.tag}.csv (+ .md, .tex)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
