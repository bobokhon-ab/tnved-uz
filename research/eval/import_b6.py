"""Turn the stored v1 outputs (B6) into runs, then score them.

    uv run python -m research.eval.import_b6 [--splits dev test]

Input: processed/v1_outputs/b6_predictions.csv (one row per pair, latest clean v1 run).
Output: runs/b6_v1_stored_<split>/{config.json, predictions.jsonl, metrics.json}.
- system "b6_v1_stored"; ranked_codes = `codes` split on spaces, in stored order; selected_codes None.
- Pairs of the split without a B6 row count as misses in the main HitRate.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib

from research.common import paths
from research.common.schema import Prediction, clean_codes
from research.eval import metrics
from research.eval.run import git_info, versions
from research.eval.score import score_predictions, select_queries, split_hash, write_json

SYSTEM = "b6_v1_stored"
SRC = paths.V1_OUTPUTS / "b6_predictions.csv"


def load_b6() -> list[dict]:
    csv.field_size_limit(10**8)
    with SRC.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_prediction(r: dict) -> Prediction:
    raw = r["codes"].split()
    ranked = clean_codes(raw)
    extras = {k: r.get(k) for k in ("result_msg", "file", "row", "time", "n_codes", "hit", "rank", "true_code")}
    extras = {f"stored_{k}" if k in ("hit", "rank", "n_codes", "true_code") else k: v for k, v in extras.items()}
    if ranked != raw:
        extras["cleaned_codes"] = True
    return Prediction(pair_id=r["pair_id"], system=SYSTEM, ranked_codes=ranked, selected_codes=None,
                      latency_s=0.0, extras=extras)


def import_split(split: str, rows: list[dict]) -> dict:
    queries = select_queries(split)
    gold = {q.pair_id: q.gold for q in queries}
    sel = [r for r in rows if r["split"] == split]
    preds = [to_prediction(r) for r in sel]
    mismatch = sum(1 for r in sel if r["pair_id"] in gold and r["true_code"] != gold[r["pair_id"]])
    not_in_split = sum(1 for r in sel if r["pair_id"] not in gold)

    run_dir = paths.RUNS / f"{SYSTEM}_{split}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(p.to_json() + "\n")
    write_json(run_dir / "config.json", {
        "run_id": run_dir.name, "system": SYSTEM,
        "system_config": {"source": str(SRC.relative_to(paths.ROOT)),
                          "source_sha256_12": hashlib.sha256(SRC.read_bytes()).hexdigest()[:12],
                          "ranked_codes": "codes column split on spaces, stored order",
                          "paid": False},
        "split": split, "split_hash": split_hash(split), "limit": None, "n_queries": len(queries),
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(), "versions": versions(),
        "import_checks": {"rows": len(sel), "gold_mismatch": mismatch, "not_in_split": not_in_split},
    })
    df, s = score_predictions(preds, queries)
    # Check: our hit must agree with the stored hit column for every imported row.
    stored = {r["pair_id"]: r["hit"] == "True" for r in sel}
    ours = dict(zip(df["pair_id"], df["hit"]))
    s["stored_hit_disagree"] = sum(1 for k, v in stored.items() if k in ours and bool(ours[k]) != v)
    s.update(run_id=run_dir.name, system=SYSTEM, split=split, split_hash=split_hash(split), limit=None,
             import_checks={"rows": len(sel), "gold_mismatch": mismatch, "not_in_split": not_in_split})
    write_json(run_dir / "metrics.json", s)
    print(f"\n=== {SYSTEM} on {split}: {len(sel)} B6 rows, {len(queries)} split pairs, "
          f"gold mismatch {mismatch}, not in split {not_in_split}, "
          f"hit disagrees with stored column: {s['stored_hit_disagree']}")
    print(metrics.format_summary(s))
    return s


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["dev", "correction", "test"])
    a = ap.parse_args(argv)
    rows = load_b6()
    for sp in a.splits:
        import_split(sp, rows)


if __name__ == "__main__":
    main()
