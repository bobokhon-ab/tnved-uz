"""B8 web leak: per-query flags and B8 metrics with and without the flagged queries (plan 5.2).

    uv run python -m research.analysis.b8_leak RUN [--split test] [--out DIR] [--min-ngram 8]

- Flags come from research.systems.b8_llm_web.leak_flags on extras["search_results"]
  (URLs, titles and page text that OpenRouter returned as url_citation annotations).
- The gold code is read here, at analysis time only. predict() never sees it.
- Groups: "text leak" = the description (whole, one line, or a long word run) is in a result;
  "gold in results" = the gold code is in a result; "any leak" = either of the two.
- Writes runs/_analysis/b8_leak/<run_id>_flags.csv (one row per query) and
  <run_id>_summary.{csv,md,tex}.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from research.analysis._common import bootstrap_ci, ci_str, load_run, out_dir, write_table
from research.eval import metrics
from research.systems.b8_llm_web import leak_flags

FLAG_COLS = ("n_results", "exact_text", "exact_line", "max_ngram", "text_leak", "gold_in_results",
             "gold_and_text_same_result")


def flags_table(run, min_ngram: int = 8) -> pd.DataFrame:
    """One row per predicted query: leak flags + hit metrics."""
    text = dict(zip(run.split_df["pair_id"], run.split_df["text"]))
    pq = metrics.per_query(run.preds, run.gold)
    if "pair_id" not in pq.columns:
        pq = pq.reset_index().rename(columns={"index": "pair_id"})
    pq = pq.set_index("pair_id")
    rows = []
    for p in run.preds:
        f = leak_flags(p, text.get(p.pair_id, ""), run.gold.get(p.pair_id), min_ngram=min_ngram)
        r = {"pair_id": p.pair_id, **{k: f[k] for k in FLAG_COLS}}
        r["any_leak"] = bool(f["text_leak"] or f["gold_in_results"])
        r["domains"] = " ".join(f["domains"])
        r["leak_urls"] = " ".join(u for u in f["leak_urls"] if u)
        r["gold_urls"] = " ".join(u for u in f["gold_urls"] if u)
        r["error"] = p.error
        for m in ("hit", "hit_at_1", "hit_at_10", "rr"):
            r[m] = pq.at[p.pair_id, m] if m in pq.columns and p.pair_id in pq.index else None
        rows.append(r)
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    groups = [("all queries", pd.Series(True, index=df.index)),
              ("without text leak", ~df["text_leak"]),
              ("without gold in results", ~df["gold_in_results"]),
              ("without any leak", ~df["any_leak"]),
              ("with text leak", df["text_leak"]),
              ("with gold in results", df["gold_in_results"])]
    rows = []
    for name, mask in groups:
        sub = df[mask]
        row = {"group": name, "n": len(sub)}
        for m, label in (("hit", "HitRate"), ("hit_at_1", "Hit@1")):
            vals = pd.to_numeric(sub[m], errors="coerce").fillna(0).astype(float).tolist()
            row[label] = ci_str(*bootstrap_ci(vals)) if vals else "–"
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--split")
    ap.add_argument("--out")
    ap.add_argument("--min-ngram", type=int, default=8)
    a = ap.parse_args(argv)
    run = load_run(a.run, split=a.split)
    df = flags_table(run, a.min_ngram)
    o = out_dir("b8_leak", a.out)
    df.to_csv(o / f"{run.run_id}_flags.csv", index=False, encoding="utf-8")
    s = summary(df)
    n_q = run.config.get("n_queries") or len(run.gold)
    notes = [f"Run {run.run_id}, split {run.split}, {len(df)} predictions of {n_q} queries in the run."
             " Missing predictions are not in any group. Search results = url_citation annotations (cited sources only).",
             f"Text leak: whole description, one line of >= 5 words, or >= {a.min_ngram} words in a row "
             "in one result. Gold in results: the gold 10-digit code in a result URL, title or text.",
             f"Counts: text leak {int(df['text_leak'].sum())}, gold in results {int(df['gold_in_results'].sum())}, "
             f"both in one result {int(df['gold_and_text_same_result'].sum())}, "
             f"no results {int((df['n_results'] == 0).sum())}.",
             "95% CI: bootstrap of the mean, 10,000 resamples, seed 42."]
    write_table(s, o, f"{run.run_id}_summary", caption="B8 with and without web-leak queries",
                label="tab:b8_leak", notes=notes)
    print(s.to_string(index=False))
    for n in notes:
        print(n)
    print(f"wrote {o}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
