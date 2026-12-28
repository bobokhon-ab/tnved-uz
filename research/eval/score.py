"""Score predictions against a split.

    uv run python -m research.eval.score runs/<run_id>
        recompute runs/<run_id>/metrics.json from predictions.jsonl (split and limit from config.json)
    uv run python -m research.eval.score path/to/predictions.jsonl --split test [--out metrics.json]
        score any predictions file against any split

Missing predictions count as misses (their number is in "n_missing").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from research.common.paths import SPLITS
from research.common.schema import Prediction, Query, load_split, read_predictions
from research.eval import metrics


def split_hash(split: str) -> str:
    """First 12 hex chars of sha256 of the split csv bytes."""
    return hashlib.sha256((SPLITS / f"{split}.csv").read_bytes()).hexdigest()[:12]


def select_queries(split: str, limit: int | None = None) -> list[Query]:
    """The runner's query list: the split in file order, first `limit` rows."""
    qs = load_split(split)
    return qs[:limit] if limit else qs


def score_predictions(preds: list[Prediction], queries: list[Query], n_boot: int = 10000):
    """Returns (per_query DataFrame, summary dict). Predictions for other pair_ids are ignored."""
    gold = {q.pair_id: q.gold for q in queries}
    df = metrics.per_query(preds, gold)
    s = metrics.summarize(df, n_boot=n_boot)
    extra = sorted({p.pair_id for p in preds} - set(gold))
    s["n_predictions_outside_split"] = len(extra)
    return df, s


def write_json(path: Path, obj) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def score_run(run_dir: Path, split: str | None = None, limit: int | None = None, quiet: bool = False) -> dict:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").exists() else {}
    split = split or cfg.get("split")
    if not split:
        raise SystemExit("no split: pass --split or keep config.json in the run folder")
    if limit is None:
        limit = cfg.get("limit")
    h = split_hash(split)
    if cfg.get("split_hash") and cfg.get("split") == split and cfg["split_hash"] != h:
        print(f"WARNING: split file changed since the run ({cfg['split_hash']} -> {h})", file=sys.stderr)
    preds = read_predictions(run_dir / "predictions.jsonl")
    df, s = score_predictions(preds, select_queries(split, limit))
    s.update(run_id=cfg.get("run_id", run_dir.name), system=cfg.get("system"), split=split,
             split_hash=h, limit=limit)
    write_json(run_dir / "metrics.json", s)
    if not quiet:
        print(f"{s['run_id']}  system={s['system']}  split={split}")
        print(metrics.format_summary(s))
    return s


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="run folder or predictions.jsonl")
    ap.add_argument("--split", help="split name (needed for a bare predictions file)")
    ap.add_argument("--limit", type=int, default=None, help="first N queries of the split")
    ap.add_argument("--out", help="metrics output path (bare predictions file only)")
    a = ap.parse_args(argv)
    t = Path(a.target)
    if t.is_dir():
        score_run(t, a.split, a.limit)
        return
    if not a.split:
        ap.error("--split is required when target is a predictions file")
    preds = read_predictions(t)
    df, s = score_predictions(preds, select_queries(a.split, a.limit))
    s.update(split=a.split, split_hash=split_hash(a.split), limit=a.limit, predictions=str(t))
    out = Path(a.out) if a.out else t.with_name(t.stem + f".metrics_{a.split}.json")
    write_json(out, s)
    print(metrics.format_summary(s))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
