"""Move exact duplicate Excel files in data/ to the macOS Trash.

Two files are exact duplicates when every sheet name and every cell value
(with its type) is the same. In each group the file with the lowest Telegram
message ID stays. The other files go to the Trash (recoverable), and each move
is written to data/removed_duplicates.csv.

Usage: python scripts/dedup_files.py [--dry-run]
"""

import collections
import csv
import hashlib
import pathlib
import subprocess
import sys

import openpyxl

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
FOLDERS = ["input/labeled", "input/unlabeled", "output"]
LOG = DATA / "removed_duplicates.csv"


def content_hash(path: pathlib.Path) -> str:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    h = hashlib.sha256()
    for ws in wb.worksheets:
        h.update(("SHEET:" + ws.title).encode())
        for row in ws.iter_rows(values_only=True):
            h.update(repr(tuple(row)).encode())
    return h.hexdigest()


def message_id(path: pathlib.Path) -> int:
    return int(path.name.split("_", 1)[0])


def main(dry_run: bool) -> None:
    rows = []
    for folder in FOLDERS:
        groups = collections.defaultdict(list)
        for f in sorted((DATA / folder).glob("*.xlsx"), key=message_id):
            groups[content_hash(f)].append(f)
        for digest, files in groups.items():
            kept, copies = files[0], files[1:]
            for c in copies:
                rows.append([folder, c.name, kept.name, digest])
    print(f"{len(rows)} exact copies found")
    if dry_run:
        for r in rows:
            print(r[:3])
        return
    new_log = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new_log:
            w.writerow(["folder", "removed_file", "kept_file", "content_sha256"])
        for folder, removed, kept, digest in rows:
            path = DATA / folder / removed
            assert (DATA / folder / kept).exists()
            subprocess.run(["trash", str(path)], check=True)
            w.writerow([folder, removed, kept, digest])
    print(f"moved {len(rows)} files to Trash; log: {LOG}")


if __name__ == "__main__":
    main("--dry-run" in sys.argv)
