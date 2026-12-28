"""Build one reference package for v2 (official TN VED of Uzbekistan, version 2022).

Inputs:
    processed/nomenclature/pdf2022/{codes,headings,notes}.csv   (scripts/parse_nomenclature_pdf.py)
    data/Пояснения AI.xlsx                                        (explanations: sections, chapters, headings)
    processed/explanations_fix/ch39_general_tail.txt              (scripts/fix_ch39_explanation.py)
Writes: processed/reference/
    codes.csv          code, name, full_name, unit, heading, heading_name, chapter, chapter_name, section, section_name
    notes.csv          level (section/chapter), key, title, text   (official 2022 PDF)
    explanations.csv   level (section/chapter/heading), key, name, text   (chapter 39 tail appended)
    README.md          sources and counts
Run: uv run -q --no-project --with openpyxl python -I scripts/build_reference.py
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import openpyxl

csv.field_size_limit(10**8)  # long notes and explanations

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "processed" / "nomenclature" / "pdf2022"
EXPL = ROOT / "data" / "Пояснения AI.xlsx"
CH39_TAIL = ROOT / "processed" / "explanations_fix" / "ch39_general_tail.txt"
OUT = ROOT / "processed" / "reference"
LEVEL = {"razdel": "section", "gruppa": "chapter", "pozitsiya": "heading"}


def read(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def write(path: Path, rows: list[dict], cols: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    notes = read(PDF / "notes.csv")
    sec_name = {n["key"]: n["title"] for n in notes if n["kind"] == "section"}
    ch_name = {n["key"]: n["title"] for n in notes if n["kind"] == "chapter"}

    codes = read(PDF / "codes.csv")
    for c in codes:
        c["chapter_name"] = ch_name.get(c["chapter"], "")
        c["section_name"] = sec_name.get(c["section"], "")
    write(OUT / "codes.csv", codes, ["code", "name", "full_name", "unit", "heading", "heading_name", "chapter",
                                     "chapter_name", "section", "section_name"])

    write(OUT / "notes.csv", [{"level": n["kind"], "key": n["key"], "title": n["title"], "text": n["text"]}
                              for n in notes], ["level", "key", "title", "text"])

    tail = CH39_TAIL.read_text(encoding="utf-8")
    expl = []
    for r in list(openpyxl.load_workbook(EXPL, read_only=True).worksheets[0].iter_rows(values_only=True))[1:]:
        _id, _parent, tree, num, name, text = (list(r) + [None] * 6)[:6]
        level = LEVEL.get(str(tree), str(tree))
        num = str(num or "").strip()
        if level == "section":
            key = num.replace("РАЗДЕЛ", "").strip()
        elif level == "chapter":
            key = f"{int(re.sub(r'[^0-9]', '', num)):02d}"
        else:
            key = num
        text = str(text or "").strip()
        if level == "chapter" and key == "39" and len(text) == 32767:
            text = text + tail  # the Excel cell was cut at its size limit
        expl.append({"level": level, "key": key, "name": str(name or "").strip(), "text": text})
    write(OUT / "explanations.csv", expl, ["level", "key", "name", "text"])

    n_lvl = lambda rows, lv, f="level": sum(1 for r in rows if r[f] == lv)
    lines = ["# Reference package: TN VED of Uzbekistan, version 2022", "",
             "Made by `scripts/build_reference.py`. Used by v2 and by all baselines.", "",
             "| File | Rows | Source |", "|---|---|---|",
             f"| codes.csv | {len(codes):,} 10-digit codes | official PDF `data/1703156077.pdf` (in force from Jan 1, 2023) |",
             f"| notes.csv | {n_lvl(notes, 'section', 'kind')} sections, {n_lvl(notes, 'chapter', 'kind')} chapters "
             f"| same PDF |",
             f"| explanations.csv | {n_lvl(expl, 'section')} sections, {n_lvl(expl, 'chapter')} chapters, "
             f"{n_lvl(expl, 'heading')} headings | `data/Пояснения AI.xlsx`; chapter 39 end from the EAEU text |", "",
             f"- Empty explanation texts: {sum(1 for e in expl if not e['text'])}.",
             f"- Longest explanation: {max(len(e['text']) for e in expl):,} characters "
             f"(chapter 39 after the fix: {len(next(e['text'] for e in expl if e['level'] == 'chapter' and e['key'] == '39')):,}).",
             "- The v1 re-run uses the files v1 used (client Excel files), not this package."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
