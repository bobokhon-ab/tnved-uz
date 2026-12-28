"""Recover the end of the chapter 39 explanation (general provisions).

Problem: in data/Пояснения AI.xlsx the cell for "Группа 39" is cut at 32,767 characters
(the Excel cell limit). It ends with "...могут сравниваться между собой только мономерные звенья, относящиес".
Source of the missing text: the official EAEU explanations for chapter 39,
https://eec.eaeunion.org/upload/files/catr/psn/psn39.pdf  (saved as data/psn39_eaeu_explanations_ch39.pdf).
The Excel text and the EAEU text match word for word at the start and at the cut point.

Writes: processed/explanations_fix/ch39_general_tail.txt  (text that continues the cut cell)
Run: uv run -q --no-project --with openpyxl --with pypdf python -I scripts/fix_ch39_explanation.py
"""

import re
from pathlib import Path

import openpyxl
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "psn39_eaeu_explanations_ch39.pdf"
XLSX = ROOT / "data" / "Пояснения AI.xlsx"
OUT = ROOT / "processed" / "explanations_fix" / "ch39_general_tail.txt"
CUT = "только мономерные звенья, относящиес"
END = "Подгруппа I"

text = "\n".join(p.extract_text() or "" for p in PdfReader(PDF).pages)
text = re.sub(r"Раздел VII\s+Группа 39\s+\d+\s*\n", "", text)  # page headers: "Раздел VII Группа 39 / 758"
flex = lambda s: r"\s+".join(map(re.escape, s.split()))
m = re.search(flex(CUT), text)
e = re.search(flex(END) + r"\s+ПЕРВИЧНЫЕ ФОРМЫ", text[m.end():])
tail = text[m.end(): m.end() + e.start()].rstrip()

rows = openpyxl.load_workbook(XLSX, read_only=True).worksheets[0].iter_rows(values_only=True)
cell = next(r[5] for r in rows if r[3] == "Группа 39")
assert len(cell) == 32767 and cell.endswith("относящиес"), "the Excel cell is not the known cut cell"
norm = lambda s: " ".join(s.split())
assert norm(cell)[-300:] in norm(text), "the Excel text does not match the EAEU text"

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(tail, encoding="utf-8")
print(f"tail: {len(tail)} characters -> {OUT.relative_to(ROOT)}")
print("start:", repr(tail[:120]))
print("end:  ", repr(tail[-160:]))
