"""Make the dev / correction / test splits (plan sections 4.1.1 and 4.3).

Reads:  processed/labeled_clean.csv   (from scripts/clean_data.py)
Writes: processed/splits/dev.csv, correction.csv, test.csv, SPLITS_REPORT.md

- dev (200): tuning only.  correction (300): expert-correction index for ablation A4.
  test (rest): final numbers, run once per final system.
- Stratified by 2-digit chapter (largest-remainder allocation), seed 42.
- A group_id (same text after case and punctuation removal) never crosses splits.
- Pool (owner decisions, Dec 23, 2026): raw pairs only. Out of the pool:
  * SELF_LEARN_DATASET rows: they are rewrites of other rows (same goods, cleaner words).
    They are linked to their originals in rewrites.csv (for the raw-vs-rewritten analysis).
  * pairs whose code is not in the official 2022 code list (old or foreign codes) -> excluded.csv.

Run: uv run -q --no-project python -I scripts/make_splits.py
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "processed" / "labeled_clean.csv"
CODES_2022 = ROOT / "processed" / "nomenclature" / "pdf2022" / "codes.csv"  # scripts/parse_nomenclature_pdf.py
OUT = ROOT / "processed" / "splits"
SEED = 42
SIZES = {"dev": 200, "correction": 300}  # test = the rest


# Publication fixes (owner decision, Dec 23, 2026). They change text and file names only,
# never pair_id, group_id or the split of a pair.
VIN_RE = re.compile(r"\b(?=[A-HJ-NPR-Z0-9]*\d)(?=[A-HJ-NPR-Z0-9]*[A-HJ-NPR-Z])[A-HJ-NPR-Z0-9]{17}\b")
VIN_TEXT = "[VIN]"


def publication_fixes(all_rows: list[dict]) -> dict[str, str]:
    """Mask VINs (a VIN leads to a car owner) and give source files neutral names.

    Returns the old -> new file name map (kept private in processed/splits/source_map.csv).
    """
    files = sorted({f.strip() for r in all_rows for f in r["sources"].split(";") if f.strip()})
    names = {f: f"file_{i:02d}{Path(f).suffix}" for i, f in enumerate(files, 1)}
    for r in all_rows:
        r["text"] = VIN_RE.sub(VIN_TEXT, r["text"])
        r["sources"] = "; ".join(names[f.strip()] for f in r["sources"].split(";") if f.strip())
        f, _, row = r["first_row"].partition("#")
        r["first_row"] = f"{names.get(f.strip(), f)}#{row}" if row else names.get(f.strip(), f)
    return names


def source_group(sources: str) -> str:
    if "SELF_LEARN" in sources:
        return "self_learn"
    if "Ozon" in sources:
        return "ozon"
    return "declarations"


def allocate(counts: dict[str, int], target: int, total: int) -> dict[str, int]:
    """Largest-remainder allocation of `target` items over strata, proportional to counts."""
    exact = {k: n * target / total for k, n in counts.items()}
    alloc = {k: int(v) for k, v in exact.items()}
    rest = target - sum(alloc.values())
    for k in sorted(exact, key=lambda k: (-(exact[k] - alloc[k]), k))[:rest]:
        alloc[k] += 1
    return alloc


def words(t: str) -> set[str]:
    import re
    return {w for w in re.findall(r"\w+", t.lower()) if len(w) > 2 and not w.isdigit()} | \
        set(re.findall(r"[A-Za-z0-9]*\d[A-Za-z0-9]{3,}", t))


def link_rewrites(rewrites: list[dict], all_rows: list[dict], split_of: dict) -> list[dict]:
    """Link each rewrite to the original raw pair with the same code and the largest word overlap."""
    by_code = defaultdict(list)
    for r in all_rows:
        if r["source_group"] != "self_learn":
            by_code[r["code"]].append(r)
    out = []
    for r in sorted(rewrites, key=lambda r: r["pair_id"]):
        a = words(r["text"])
        best, score = None, 0.0
        for o in by_code.get(r["code"], []):
            sc = len(a & words(o["text"])) / max(1, len(a))
            if sc > score:
                best, score = o, sc
        out.append({"rewrite_pair_id": r["pair_id"], "original_pair_id": best["pair_id"] if best else "",
                    "original_split": split_of.get(best["pair_id"], "excluded") if best else "",
                    "code": r["code"], "word_overlap": round(score, 3), "rewrite_text": r["text"],
                    "original_text": best["text"] if best else ""})
    return out


def main() -> None:
    all_rows = list(csv.DictReader(SRC.open(encoding="utf-8")))
    for r in all_rows:
        r["source_group"] = source_group(r["sources"])
    n_vin_before = sum(bool(VIN_RE.search(r["text"])) for r in all_rows)
    file_names = publication_fixes(all_rows)
    valid = {r["code"] for r in csv.DictReader(CODES_2022.open(encoding="utf-8"))}
    rewrites = [r for r in all_rows if r["source_group"] == "self_learn"]
    excluded = [r for r in all_rows if r["source_group"] != "self_learn" and r["code"] not in valid]
    rows = [r for r in all_rows if r["source_group"] != "self_learn" and r["code"] in valid]

    # units = groups (all size 1 now, but keep groups together if any appear)
    groups = defaultdict(list)
    for r in rows:
        groups[r["group_id"]].append(r)
    units = sorted(groups.values(), key=lambda g: g[0]["pair_id"])  # stable order before shuffle
    by_ch = defaultdict(list)
    for g in units:
        by_ch[g[0]["chapter"]].append(g)

    rng = random.Random(SEED)
    for ch in sorted(by_ch):
        rng.shuffle(by_ch[ch])

    total = len(units)
    counts = {ch: len(gs) for ch, gs in by_ch.items()}
    split_of = {}
    remaining = dict(counts)
    offset = {ch: 0 for ch in by_ch}
    left_total = total
    for name, size in SIZES.items():
        alloc = allocate(remaining, size, left_total)
        for ch, k in alloc.items():
            for g in by_ch[ch][offset[ch]:offset[ch] + k]:
                for r in g:
                    split_of[r["pair_id"]] = name
            offset[ch] += k
            remaining[ch] -= k
        left_total -= size
    for ch, gs in by_ch.items():
        for g in gs[offset[ch]:]:
            for r in g:
                split_of[r["pair_id"]] = "test"

    OUT.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    names = ["dev", "correction", "test"]
    report = ["# Splits report", "", f"Source: `processed/labeled_clean.csv` ({len(all_rows):,} pairs). "
              f"Seed {SEED}. Stratified by chapter. Made by `scripts/make_splits.py`.", "",
              "| Split | Pairs | Codes | Chapters | declarations | self_learn | ozon | sha256 (first 12) |",
              "|---|---|---|---|---|---|---|---|"]
    parts = {}
    for name in names:
        part = sorted((r for r in rows if split_of[r["pair_id"]] == name), key=lambda r: r["pair_id"])
        parts[name] = part
        path = OUT / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(part)
        sg = Counter(r["source_group"] for r in part)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        report.append(f"| {name} | {len(part):,} | {len({r['code'] for r in part}):,} | "
                      f"{len({r['chapter'] for r in part})} | {sg['declarations']} | {sg['self_learn']} | "
                      f"{sg['ozon']} | `{digest}` |")

    # checks
    ids = [set(r["pair_id"] for r in parts[n]) for n in names]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "splits overlap"
    assert sum(map(len, ids)) == len(rows), "rows lost"
    gid = {n: {r["group_id"] for r in parts[n]} for n in names}
    assert not (gid["dev"] & gid["test"] or gid["correction"] & gid["test"] or gid["dev"] & gid["correction"])
    test_codes = {r["code"] for r in parts["test"]}
    corr_codes = {r["code"] for r in parts["correction"]}
    dev_codes = {r["code"] for r in parts["dev"]}
    report += ["", "Checks passed: no pair or group in two splits; no pair lost.", "",
               "## Code overlap (same code, different text)", "",
               f"- Test pairs whose code also occurs in the correction split: "
               f"{sum(r['code'] in corr_codes for r in parts['test']):,} of {len(parts['test']):,}. "
               "Only these test pairs can gain from expert corrections (ablation A4).",
               f"- Test pairs whose code also occurs in dev: {sum(r['code'] in dev_codes for r in parts['test']):,}.",
               f"- Test codes never seen in dev or correction: {len(test_codes - dev_codes - corr_codes):,} "
               f"of {len(test_codes):,}.",
               "", "## Pairs per chapter (top 10)", "", "| Chapter | dev | correction | test |", "|---|---|---|---|"]
    cc = {n: Counter(r["chapter"] for r in parts[n]) for n in names}
    for ch, _ in Counter(r["chapter"] for r in rows).most_common(10):
        report.append(f"| {ch} | {cc['dev'][ch]} | {cc['correction'][ch]} | {cc['test'][ch]} |")
    # excluded pairs and rewrites
    with (OUT / "excluded.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["pair_id", "code", "reason", "sources", "text"], extrasaction="ignore")
        w.writeheader()
        w.writerows({**r, "reason": "code not in the official 2022 list"} for r in excluded)
    with (OUT / "source_map.csv").open("w", encoding="utf-8", newline="") as fh:  # private, not released
        w = csv.writer(fh)
        w.writerow(["original_file", "released_name"])
        w.writerows(sorted(file_names.items(), key=lambda kv: kv[1]))
    links = link_rewrites(rewrites, all_rows, split_of)
    with (OUT / "rewrites.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["rewrite_pair_id", "original_pair_id", "original_split", "code",
                                           "word_overlap", "rewrite_text", "original_text"])
        w.writeheader()
        w.writerows(links)
    by_split = Counter(l["original_split"] for l in links)
    report[3:3] = [f"Pool: {len(rows):,} raw pairs. Out of the pool: {len(rewrites)} SELF_LEARN rewrites "
                   f"(linked in `rewrites.csv`), {len(excluded)} pairs with codes not in the 2022 list "
                   f"(`excluded.csv`).", ""]
    report += ["", "## Publication fixes", "",
               f"- VINs masked as `{VIN_TEXT}` in {n_vin_before} texts (a VIN leads to the car owner).",
               f"- {len(file_names)} source files renamed to `file_NN` (map in `source_map.csv`, not released).",
               "- pair_id, group_id and split membership do not change."]
    report += ["", "## SELF_LEARN rewrites", "",
               f"- Linked to an original: {sum(1 for l in links if l['original_pair_id'])} of {len(links)}. "
               f"Original in: dev {by_split['dev']}, correction {by_split['correction']}, test {by_split['test']}, "
               f"excluded {by_split['excluded']}.",
               "- Use: give the rewrite of a test item as an alternative query for that item (raw vs rewritten). "
               "Never put rewrites in an index."]
    (OUT / "SPLITS_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
