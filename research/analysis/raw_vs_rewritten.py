"""Raw query vs LLM-rewritten query (SELF_LEARN) for one system, paired on the same items.

Make the splits first: uv run python scripts/make_rewrite_splits.py  (-> rw_raw.csv, rw_llm.csv)
Run the system on rw_llm, then:

    uv run python -m research.analysis.raw_vs_rewritten --raw RUN_ON_TEST --llm RUN_ON_RW_LLM [--tag NAME]
    uv run python -m research.analysis.raw_vs_rewritten --raw RUN_ON_RW_RAW --llm RUN_ON_RW_LLM [--tag NAME]

rw_raw rows are the test rows themselves (same text, same code) under new ids "rw_" + rewrite_pair_id.
So no second raw run is needed: when --raw is a run on the test split, its predictions are mapped to the
rw_ ids through rewrites.csv (original_pair_id -> rewrite_pair_id), and texts and codes are checked.

Δ = rewritten − raw on the common pair_ids. Also by word-overlap bin of the rewrite (from rewrites.csv)
and by text length of the raw query. Answers: how much does an LLM rewrite of the query help?
"""
from __future__ import annotations

import argparse
import dataclasses
import sys

import pandas as pd

from research.analysis._common import (
    MetricsMissing,
    Run,
    as_float,
    bootstrap_source,
    ci_str,
    load_run,
    load_split_df,
    mcnemar_test,
    out_dir,
    p_str,
    paired_test,
    per_query,
    pp_str,
    summary_row,
    write_table,
)
from research.common.paths import SPLITS

METRICS = [("hit", "HitRate"), ("hit_at_1", "Hit@1"), ("hit6", "6-digit"), ("hit4", "4-digit"), ("rr", "MRR")]
OVERLAP_BINS = [0, 0.5, 0.8, 1.0001]
OVERLAP_LABELS = ["<0.5", "0.5–0.8", "≥0.8"]


def paired_rows(raw: pd.DataFrame, llm: pd.DataFrame, group: str = "all") -> list[dict]:
    rows = []
    for col, label in METRICS:
        if col not in raw or col not in llm:
            continue
        a, b = as_float(llm[col]), as_float(raw[col])
        t = paired_test(a, b)
        row = {"group": group, "metric": label, "n": len(a), "raw": float(b.mean()), "rewritten": float(a.mean()),
               "diff": t["diff"], "lo": t["lo"], "hi": t["hi"], "p_boot": t["p"]}
        if col in ("hit", "hit_at_1", "hit6", "hit4"):
            mc = mcnemar_test(a > 0, b > 0)
            row.update({"mcnemar_p": mc["p"], "rw_only": mc["a_only"], "raw_only": mc["b_only"]})
        rows.append(row)
    return rows


def map_test_run_to_rw_raw(run: Run, rewrites_path, splits_dir=None) -> Run:
    """Return the test run as a run on rw_raw: pair_ids renamed original -> "rw_" + rewrite_pair_id.

    Raises ValueError if a mapped row has a different text or code in rw_raw than in the test split.
    """
    rw = pd.read_csv(rewrites_path, dtype=str, keep_default_na=False)
    rw = rw[rw["original_split"] == run.split]
    to_rw = dict(zip(rw["original_pair_id"], "rw_" + rw["rewrite_pair_id"]))
    raw_df = load_split_df("rw_raw", splits_dir)
    raw_idx = raw_df.set_index("pair_id")
    src_idx = run.split_df.set_index("pair_id")
    bad = []
    preds = []
    for p in run.preds:
        new = to_rw.get(p.pair_id)
        if new is None or new not in raw_idx.index:
            continue
        if (raw_idx.at[new, "text"] != src_idx.at[p.pair_id, "text"]
                or raw_idx.at[new, "code"] != src_idx.at[p.pair_id, "code"]):
            bad.append(p.pair_id)
        preds.append(dataclasses.replace(p, pair_id=new))
    if bad:
        raise ValueError(f"{len(bad)} test rows differ from their rw_raw copy (text or code), e.g. {bad[:3]}; "
                         "re-make the rw splits or run the system on rw_raw")
    if not preds:
        raise ValueError(f"no prediction of {run.run_id} maps to an rw_raw id through {rewrites_path}")
    return Run(run_id=f"{run.run_id} (test rows mapped to rw_raw)", path=run.path, config=run.config,
               flat=run.flat, system=run.system, split="rw_raw", preds=preds,
               gold=dict(zip(raw_df["pair_id"], raw_df["code"])), split_df=raw_df, metrics_json=run.metrics_json)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True,
                    help="run on split rw_raw, or on test (then mapped to rw_raw ids through --rewrites)")
    ap.add_argument("--llm", required=True, help="run on split rw_llm")
    ap.add_argument("--splits-dir")
    ap.add_argument("--rewrites", default=str(SPLITS / "rewrites.csv"))
    ap.add_argument("--tag")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        r_raw = load_run(a.raw, None, a.splits_dir)
        if not r_raw.split.startswith("rw_raw"):
            r_raw = map_test_run_to_rw_raw(r_raw, a.rewrites, a.splits_dir)
            print(f"raw side: {len(r_raw.preds)} predictions of the {a.raw} run mapped to rw_raw ids")
        r_llm = load_run(a.llm, None, a.splits_dir)
        warn = []
        if r_raw.system != r_llm.system:
            warn.append(f"WARNING: different systems: {r_raw.system} vs {r_llm.system}")
        if not (r_raw.split.startswith("rw_raw") and r_llm.split.startswith("rw_llm")):
            warn.append(f"WARNING: expected splits rw_raw / rw_llm, got {r_raw.split} / {r_llm.split}")
        p_raw, p_llm = per_query(r_raw), per_query(r_llm)
        ids = sorted(set(p_raw.index) & set(p_llm.index))
        if not ids:
            raise ValueError("no common pair_ids")
        p_raw, p_llm = p_raw.loc[ids], p_llm.loc[ids]
        rows = paired_rows(p_raw, p_llm)
        # by word overlap of the rewrite with the raw text
        rw = pd.read_csv(a.rewrites, dtype=str, keep_default_na=False)
        ov = dict(zip("rw_" + rw["rewrite_pair_id"], pd.to_numeric(rw["word_overlap"], errors="coerce")))
        bins = pd.cut(pd.Series([ov.get(i) for i in ids], index=ids, dtype=float), OVERLAP_BINS,
                      labels=OVERLAP_LABELS, right=False)
        lens = r_raw.split_df.set_index("pair_id")["text"].str.len().reindex(ids)
        lbins = pd.cut(lens, [0, 100, 200, 500, 10**9], labels=["<100", "100–199", "200–499", "≥500"], right=False)
        by = []
        for name, series in (("overlap", bins), ("raw length", lbins)):
            for g in series.cat.categories:
                gid = series.index[series == g].tolist()
                if len(gid) >= 2:
                    by += [dict(r, group=f"{name} {g}") for r in paired_rows(p_raw.loc[gid], p_llm.loc[gid])
                           if r["metric"] == "HitRate"]
        s_raw, s_llm = summary_row(p_raw), summary_row(p_llm)
    except MetricsMissing as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    for w in warn:
        print(w, file=sys.stderr)
    d = out_dir("raw_vs_rewritten", a.out)
    stem = a.tag or f"rw_{r_raw.system}"
    notes = [f"Runs: raw {r_raw.run_id} ({r_raw.split}), rewritten {r_llm.run_id} ({r_llm.split}); n = {len(ids)}.",
             "Rewritten text = SELF_LEARN row (LLM rewrite saved by the v1 bot) of the same goods, same code.",
             "Δ = rewritten − raw. Paired bootstrap 10,000 resamples, seed 42; McNemar on binary metrics.",
             f"HitRate raw {ci_str(s_raw['hit'], s_raw['hit_lo'], s_raw['hit_hi'])}, "
             f"rewritten {ci_str(s_llm['hit'], s_llm['hit_lo'], s_llm['hit_hi'])} (CI: {bootstrap_source()})."] + warn
    df = pd.DataFrame(rows)
    write_table(df, d, stem, caption=f"Raw vs rewritten query ({r_raw.system}, n={len(ids)})", notes=notes)
    write_table(pd.DataFrame(by), d, stem + "_by_group", caption="HitRate, raw vs rewritten, by group", notes=notes)
    pv = pd.DataFrame({"Metric": df["metric"], "Raw": df["raw"], "Rewritten": df["rewritten"],
                       "Δ pp [95% CI]": [pp_str(x, lo, hi) for x, lo, hi in zip(df["diff"], df["lo"], df["hi"])],
                       "p (boot)": [p_str(p) for p in df["p_boot"]],
                       "p (McNemar)": [p_str(p) for p in df.get("mcnemar_p", pd.Series([float('nan')] * len(df)))]})
    write_table(pv, d, stem + "_paper", caption=f"Effect of an LLM rewrite of the query (n={len(ids)})",
                label="tab:raw_vs_rewritten", notes=notes)
    print(f"wrote {d / stem}.csv (+ _by_group, _paper); n = {len(ids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
