"""Compare several runs on the same split, with paired tests against a reference run.

--pairing common (default): every run is scored on the intersection of pair_ids that ALL runs predicted.
--pairing pairwise: every run is scored on its own intersection with the reference (n per row), so one
    short run (e.g. 50 queries, or stored outputs with gaps) does not shrink the other rows.
The n column always shows the rows behind each line.
Cost ($/q) is the uncached cost (cache hits at full price); latency uses live rows only (see _common.cost_info).

    uv run python -m research.analysis.compare RUN_A RUN_B RUN_C --reference RUN_A [--tag main]
        [--pairing common|pairwise] [--label RUN_A="v2 full"] [--split test] [--out DIR]

Writes runs/_analysis/compare/<tag>.{csv,md,tex}.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from research.analysis._common import (
    MetricsMissing,
    Run,
    as_float,
    bootstrap_source,
    ci_str,
    common_ids,
    load_run,
    mcnemar_test,
    out_dir,
    p_str,
    paired_test,
    parse_labels,
    per_query,
    pp_str,
    summary_row,
    write_table,
)


def compare_runs(runs: list[Run], reference: int = 0, labels: dict[str, str] | None = None,
                 pairing: str = "common") -> tuple[pd.DataFrame, list[str]]:
    """One row per run: metrics on the common pair_ids + paired tests vs runs[reference].

    pairing="common": one id set for all rows (returned). pairing="pairwise": each row uses its own
    intersection with the reference; the returned ids are the union of those sets.
    """
    if pairing not in ("common", "pairwise"):
        raise ValueError(f"pairing must be 'common' or 'pairwise', got {pairing!r}")
    labels = labels or {}
    pqs = [per_query(r) for r in runs]
    ids = common_ids(pqs)
    if pairing == "common" and not ids:
        raise ValueError("the runs share no pair_id with a prediction")
    all_ids: set[str] = set()
    rows = []
    for i, (run, pq) in enumerate(zip(runs, pqs)):
        row_ids = ids if pairing == "common" else common_ids([pqs[reference], pq])
        if not row_ids:
            raise ValueError(f"{run.run_id} shares no pair_id with the reference")
        all_ids |= set(row_ids)
        ref = pqs[reference].loc[row_ids]
        sub = pq.loc[row_ids]
        row = {"run": labels.get(run.run_id, run.run_id), "run_id": run.run_id, "system": run.system,
               "split": run.split, "n_pred": len(pq), "n_missing": run.n_missing}
        row.update(summary_row(sub))
        if i == reference:
            row.update({k: float("nan") for k in ("d_hit", "d_hit_lo", "d_hit_hi", "p_hit_boot", "d_rr",
                                                  "d_rr_lo", "d_rr_hi", "p_rr_boot", "mcnemar_p")})
            row.update({"run_only": 0, "ref_only": 0})
        else:
            th = paired_test(as_float(sub["hit"]), as_float(ref["hit"]))
            tr = paired_test(as_float(sub["rr"]), as_float(ref["rr"]))
            mc = mcnemar_test(as_float(sub["hit"]) > 0, as_float(ref["hit"]) > 0)
            row.update({"d_hit": th["diff"], "d_hit_lo": th["lo"], "d_hit_hi": th["hi"], "p_hit_boot": th["p"],
                        "d_rr": tr["diff"], "d_rr_lo": tr["lo"], "d_rr_hi": tr["hi"], "p_rr_boot": tr["p"],
                        "mcnemar_p": mc["p"], "run_only": mc["a_only"], "ref_only": mc["b_only"]})
        rows.append(row)
    return pd.DataFrame(rows), (ids if pairing == "common" else sorted(all_ids))


def paper_view(df: pd.DataFrame) -> pd.DataFrame:
    """Compact columns for the paper table."""
    out = pd.DataFrame({
        "System": df["run"], "n": df["n"],
        "HitRate [95% CI]": [ci_str(m, lo, hi) for m, lo, hi in zip(df["hit"], df["hit_lo"], df["hit_hi"])],
        "H@1": df["hit_at_1"], "H@3": df["hit_at_3"], "H@5": df["hit_at_5"], "H@10": df["hit_at_10"],
        "MRR": df["mrr"], "6-dig": df["hit6"], "|S|": df["set_size_mean"], "Empty": df["empty_share"],
        "$/q": df["cost_per_query"], "p50 s": df["latency_p50"], "p95 s": df["latency_p95"],
        "ΔHit pp [CI]": [pp_str(d, lo, hi) for d, lo, hi in zip(df["d_hit"], df["d_hit_lo"], df["d_hit_hi"])],
        "p (McNemar)": [p_str(p) for p in df["mcnemar_p"]],
    })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="run folders or run ids under runs/")
    ap.add_argument("--reference", help="run id or folder used as reference (default: first run)")
    ap.add_argument("--split", help="override the split from config.json")
    ap.add_argument("--splits-dir", help="folder with split CSVs (default processed/splits)")
    ap.add_argument("--label", action="append", help="RUN_ID=LABEL for the table")
    ap.add_argument("--pairing", choices=("common", "pairwise"), default="common",
                    help="common: one id set for all rows; pairwise: each row vs the reference on its own overlap")
    ap.add_argument("--tag", default=None, help="output file stem (default: compare_<split>)")
    ap.add_argument("--out", help="output folder (default runs/_analysis/compare)")
    a = ap.parse_args(argv)
    try:
        runs = [load_run(r, a.split, a.splits_dir) for r in a.runs]
        splits = {r.split for r in runs}
        if len(splits) > 1:
            print(f"ERROR: runs use different splits: {sorted(splits)}", file=sys.stderr)
            return 2
        ref_idx = 0
        if a.reference:
            ids = [r.run_id for r in runs]
            ref_name = load_run(a.reference, a.split, a.splits_dir).run_id
            if ref_name not in ids:
                print(f"ERROR: reference {ref_name} is not in the run list", file=sys.stderr)
                return 2
            ref_idx = ids.index(ref_name)
        df, ids = compare_runs(runs, ref_idx, parse_labels(a.label), a.pairing)
    except MetricsMissing as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    d = out_dir("compare", a.out)
    stem = a.tag or f"compare_{runs[0].split}"
    if a.pairing == "common":
        n_txt = f"n = {len(ids)}"
        notes = [f"Split: {runs[0].split}. Common pair_ids of all runs: n = {len(ids)}."]
    else:
        n_txt = f"n per row: {int(df['n'].min())}–{int(df['n'].max())}"
        notes = [f"Split: {runs[0].split}. Pairwise: each row is scored on its overlap with the reference "
                 f"(n column); the reference row uses all its predictions."]
    notes += [
             f"Reference run: {runs[ref_idx].run_id}. Δ = run − reference; paired bootstrap (10,000 resamples, seed 42).",
             "run_only / ref_only: queries hit only by the run / only by the reference (McNemar).",
             f"CI source: {bootstrap_source()}.",
             "$/q: uncached cost per query (cache hits at full price). Latency: live rows only "
             "(rows mostly served from the response cache are left out)."]
    unknown = df[df["n_cost_unknown"] > 0] if "n_cost_unknown" in df else df.iloc[0:0]
    for _, r in unknown.iterrows():
        notes.append(f"{r['run_id']}: uncached cost unknown for {int(r['n_cost_unknown'])} rows "
                     "(stored outputs, or an old run with cache hits; $/q is the mean over the other rows; a dash if none).")
    for r in runs:
        if r.n_missing:
            notes.append(f"{r.run_id}: {r.n_missing} split pairs without a prediction (left out of its rows).")
    write_table(df, d, stem, caption=f"Run comparison on {runs[0].split} ({n_txt})", notes=notes)
    pv = paper_view(df)
    write_table(pv, d, stem + "_paper", caption=f"Systems on the {runs[0].split} split ({n_txt})",
                label=f"tab:compare_{runs[0].split}",
                digits={"$/q": 4, "|S|": 1, "p50 s": 1, "p95 s": 1}, notes=notes)
    print(f"wrote {d / stem}.csv (+ .md, .tex, _paper.*); {n_txt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
