"""Make the paired splits for the raw-vs-rewritten analysis.

Reads (read only):
    processed/splits/rewrites.csv                 SELF_LEARN rewrite -> raw original link
    processed/splits/{dev,correction,test}.csv    raw originals (all split columns)
Writes:
    processed/splits/rw_raw.csv    raw original text
    processed/splits/rw_llm.csv    SELF_LEARN (LLM-rewritten) text of the same item
Both files have the same columns as the main splits and the same rows:
    pair_id = "rw_" + rewrite_pair_id, code = the shared code, other columns from the original row
    (n_chars, n_rows, maybe_truncated, code_in_text are recomputed for the rewritten text).

By default only originals in the test split are used. --originals all uses dev + correction + test
(originals in excluded.csv have codes outside the 2022 list and are never used).

Run: uv run python scripts/make_rewrite_splits.py [--originals test|all] [--splits-dir DIR] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "processed" / "splits"
POOL = ("dev", "correction", "test")


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def write_csv(path: Path, cols: list[str], rows: list[dict]) -> str:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def build(splits_dir: Path, originals: str) -> tuple[list[str], list[dict], list[dict], dict]:
    use = ("test",) if originals == "test" else POOL
    cols: list[str] = []
    orig: dict[str, dict] = {}
    for name in use:
        c, rows = read_csv(splits_dir / f"{name}.csv")
        cols = cols or c
        for r in rows:
            orig[r["pair_id"]] = r
    _, rewrites = read_csv(splits_dir / "rewrites.csv")
    raw_rows, llm_rows = [], []
    stats = {"rewrites": len(rewrites), "used": 0, "skipped_split": 0, "missing_original": 0, "code_mismatch": 0}
    for rw in sorted(rewrites, key=lambda r: r["rewrite_pair_id"]):
        if rw["original_split"] not in use:
            stats["skipped_split"] += 1
            continue
        o = orig.get(rw["original_pair_id"])
        if o is None:
            stats["missing_original"] += 1
            continue
        if o["code"] != rw["code"]:
            stats["code_mismatch"] += 1
            continue
        pid = "rw_" + rw["rewrite_pair_id"]
        raw = dict(o)
        raw["pair_id"] = pid
        llm = dict(o)
        text = rw["rewrite_text"]
        llm.update({"pair_id": pid, "text": text})
        if "n_chars" in llm:
            llm["n_chars"] = str(len(text))
        if "n_rows" in llm:
            llm["n_rows"] = str(len([ln for ln in text.split("\n") if ln.strip()]))
        if "maybe_truncated" in llm:
            llm["maybe_truncated"] = "False"
        if "code_in_text" in llm:
            llm["code_in_text"] = str(o["code"] in re.sub(r"\D", "", text))
        raw_rows.append(raw)
        llm_rows.append(llm)
        stats["used"] += 1
    return cols, raw_rows, llm_rows, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Make rw_raw.csv and rw_llm.csv (raw vs SELF_LEARN rewrite).")
    ap.add_argument("--originals", choices=("test", "all"), default="test")
    ap.add_argument("--splits-dir", default=str(SPLITS))
    ap.add_argument("--out-dir", default=None, help="default: the splits folder")
    a = ap.parse_args(argv)
    sd = Path(a.splits_dir)
    od = Path(a.out_dir) if a.out_dir else sd
    od.mkdir(parents=True, exist_ok=True)
    cols, raw, llm, st = build(sd, a.originals)
    if not raw:
        print("ERROR: no rows", file=sys.stderr)
        return 1
    h1 = write_csv(od / "rw_raw.csv", cols, raw)
    h2 = write_csv(od / "rw_llm.csv", cols, llm)
    print(f"originals: {a.originals}; rewrites: {st['rewrites']}; used: {st['used']}; "
          f"other split: {st['skipped_split']}; original missing: {st['missing_original']}; "
          f"code mismatch: {st['code_mismatch']}")
    print(f"wrote {od / 'rw_raw.csv'} (sha256 {h1}) and {od / 'rw_llm.csv'} (sha256 {h2}); "
          f"codes: {len({r['code'] for r in raw})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
