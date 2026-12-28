"""Parse the official Uzbekistan TN VED (version 2022, in force from Jan 1, 2023) from the PDF.

Source: data/1703156077.pdf  (customs.uz/public/docfiles/1703156077.pdf, 783 pages, real text layer)

Codes are read by POSITION on the page (pdfplumber words), not from plain text, because the plain
text joins table rows. Column limits come from each page's table header:
    code column  : x < x("Код") + 50
    unit column  : x >= x("Доп.") - 10
    name column  : between them
A table row starts at a line with a code, or with a leading dash ("–"). Other lines continue the row above.
The dash count gives the tree depth; the full name joins the heading name and the names of all parent rows.
Notes (section / chapter) are read from the plain text: from a title to the first table header.

Writes: processed/nomenclature/pdf2022/
    rows.csv        every table row: chapter, code (4/6/8/9/10 digits or empty), depth, name, unit, mark, page
    codes.csv       10-digit codes: code, name, full_name, unit, mark, heading, heading_name, chapter, section
    headings.csv    4-digit headings with names
    notes.csv       section and chapter notes (title, full text)
    CHECKS.md       validation results

Run: uv run -q --no-project --with pdfplumber --with openpyxl python -I scripts/parse_nomenclature_pdf.py
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl
import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "1703156077.pdf"
OUT = ROOT / "processed" / "nomenclature" / "pdf2022"
LABELS = ROOT / "processed" / "labeled_clean.csv"
HEADINGS_XLSX = ROOT / "data" / "ТНВЭД AI позиции.xlsx"
SITE_CODES = ROOT / "processed" / "nomenclature" / "site_current" / "codes.csv"  # from scripts/download_tnved_table.py

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV",
         "XVI", "XVII", "XVIII", "XIX", "XX", "XXI"]
DASH = {"–", "-", "—"}
CODE_PART = re.compile(r"^\d{1,4}$")


def group_lines(words, tol=2.5):
    """Group words into text lines by their top coordinate."""
    lines = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(lines[-1][0] - w["top"]) <= tol:
            lines[-1][1].append(w)
        else:
            lines.append([w["top"], [w]])
    return [(top, sorted(ws, key=lambda w: w["x0"])) for top, ws in lines]


def page_layout(words):
    """Return (header_bottom, code_right, unit_left) if the page has a table header, else None."""
    kod = [w for w in words if w["text"] == "Код"]
    dop = [w for w in words if w["text"] == "Доп."]
    naim = [w for w in words if w["text"] == "Наименование"]
    if not (kod and dop and naim):
        return None
    k, d = kod[0], dop[0]
    izm = [w for w in words if w["text"] == "изм." and abs(w["x0"] - d["x0"]) < 15 and w["top"] > d["top"]]
    bottom = max(w["bottom"] for w in [k, d, naim[0]] + izm[:1])
    return bottom + 1, k["x0"] + 50, d["x0"] - 10


def parse_tables(pdf) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    page_texts: list[str] = []
    chapter = None
    for pi, page in enumerate(pdf.pages):
        words = page.extract_words(x_tolerance=1.5, keep_blank_chars=False)
        page_texts.append(page.extract_text() or "")
        # chapter title on this page ("ГРУППА 81") sets the chapter for rows below it
        titles = []
        for top, ws in group_lines(words):
            t = " ".join(w["text"] for w in ws)
            m = re.fullmatch(r"ГРУППА\s+(\d{1,2})", t.strip())
            if m:
                titles.append((top, f"{int(m.group(1)):02d}"))
        layout = page_layout(words)
        if not layout:
            if titles:
                chapter = titles[-1][1]
            continue
        header_bottom, code_right, unit_left = layout
        for top, ws in group_lines([w for w in words if w["top"] >= header_bottom]):
            for t_top, ch in titles:
                if t_top <= top:
                    chapter = ch
            code_ws = [w for w in ws if w["x1"] <= code_right + 5]
            unit_ws = [w for w in ws if w["x0"] >= unit_left]
            name_ws = [w for w in ws if w not in code_ws and w not in unit_ws]
            # a lone page number at the bottom (centered, so it can fall in any column)
            if len(ws) == 1 and ws[0]["text"].isdigit() and len(ws[0]["text"]) <= 3 \
                    and ws[0]["top"] > page.height - 70:
                continue
            mark = "".join(w["text"] for w in code_ws if not CODE_PART.match(w["text"]))
            code_parts = [w["text"] for w in code_ws if CODE_PART.match(w["text"])]
            code = "".join(code_parts)
            name_tokens = [w["text"] for w in name_ws]
            unit = " ".join(w["text"] for w in unit_ws)
            line_text = " ".join(name_tokens)
            # subgroup title inside a table, e.g. "V. СОЕДИНЕНИЯ С АЛЬДЕГИДНОЙ ФУНКЦИОНАЛЬНОЙ ГРУППОЙ"
            if not code and not unit and re.match(r"^[IVXL]+\.\s+[А-ЯЁ]", line_text) \
                    and not re.search(r"[a-zа-яё]", line_text):
                if rows and rows[-1].get("subgroup") and rows[-1]["page"] == pi + 1:
                    rows[-1]["name"] += " " + line_text
                else:
                    rows.append({"page": pi + 1, "chapter": chapter, "code": "", "code_parts": "", "mark": "",
                                 "depth": -1, "name": line_text, "unit": "", "subgroup": True})
                continue
            if rows and rows[-1].get("subgroup") and not code and not (name_tokens and name_tokens[0] in DASH):
                rows[-1]["name"] += " " + line_text  # rest of a subgroup title
                continue
            starts_row = bool(code) or (name_tokens and name_tokens[0] in DASH)
            if starts_row or not rows:
                depth = 0
                while depth < len(name_tokens) and name_tokens[depth] in DASH:
                    depth += 1
                rows.append({"page": pi + 1, "chapter": chapter, "code": code, "code_parts": " ".join(code_parts),
                             "mark": mark, "depth": depth, "name": " ".join(name_tokens[depth:]),
                             "unit": unit})
            else:  # continuation of the row above
                r = rows[-1]
                r["name"] = (r["name"] + " " + " ".join(name_tokens)).strip()
                r["unit"] = (r["unit"] + " " + unit).strip()
                if code_parts:  # should not happen: report in checks
                    r.setdefault("odd", []).append(" ".join(code_parts))
    return rows, page_texts


def build_codes(rows: list[dict]) -> list[dict]:
    """Full names: heading name + names of parent rows (by dash depth)."""
    out = []
    heading = heading_name = None
    stack: dict[int, str] = {}
    for r in rows:
        if r.get("subgroup"):
            continue
        name = re.sub(r"\s+", " ", r["name"]).strip()
        if r["depth"] == 0 and r["code"]:  # a heading row, printed as "0101", "0205 00" or "1903 00 000 0"
            heading, heading_name, stack = r["code"][:4], name, {}
            if len(r["code"]) < 10:
                continue
        stack[r["depth"]] = name
        for d in [d for d in stack if d > r["depth"]]:
            del stack[d]
        if len(r["code"]) == 10:
            parts = [heading_name] + [stack[d] for d in sorted(stack) if 0 < d <= r["depth"]]
            full = " : ".join(p.rstrip(":").strip() for p in parts if p)
            unit = r["unit"].strip()
            out.append({"code": r["code"], "name": name, "full_name": full,
                        "unit": "" if unit in DASH else unit, "mark": r["mark"],
                        "heading": r["code"][:4], "heading_name": heading_name or "",
                        "heading_ok": heading == r["code"][:4], "chapter": r["chapter"], "page": r["page"]})
    return out


def parse_notes(page_texts: list[str]) -> list[dict]:
    full = "\n".join(page_texts)
    marks = [(m.start(), "section", m.group(1)) for m in re.finditer(r"^\s*РАЗДЕЛ\s+([IVXL]+)\s*$", full, re.M)]
    marks += [(m.start(), "chapter", f"{int(m.group(1)):02d}")
              for m in re.finditer(r"^\s*ГРУППА\s+(\d{1,2})\s*$", full, re.M)]
    marks.sort()
    notes = []
    for i, (pos, kind, key) in enumerate(marks):
        nxt = marks[i + 1][0] if i + 1 < len(marks) else len(full)
        block = full[pos:nxt]
        # the chapter's code table starts with its column header; notes end there
        h = re.search(r"Код\s+ТН\s+ВЭД\s+Наименование|^(?:Доп\.\s*\n\s*Код|Код\s+Доп\.)", block, re.M)
        if h:
            block = block[:h.start()]
        lines = [ln.strip() for ln in block.split("\n")[1:]]
        lines = [ln for ln in lines if ln and not re.fullmatch(r"\d{1,3}", ln)]  # page numbers
        title, body = [], []
        for ln in lines:
            if not body and ln.upper() == ln and not re.match(r"^\d", ln):
                title.append(ln)
            else:
                body.append(ln)
        notes.append({"kind": kind, "key": key, "title": " ".join(title),
                      "text": "\n".join(body).strip()})
    return notes


def write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with pdfplumber.open(PDF) as pdf:
        rows, page_texts = parse_tables(pdf)
    codes = build_codes(rows)
    notes = parse_notes(page_texts)

    # section of each chapter (from the order of titles in the notes)
    sec_of, cur = {}, None
    for n in notes:
        if n["kind"] == "section":
            cur = n["key"]
        else:
            sec_of[n["key"]] = cur
    for c in codes:
        c["section"] = sec_of.get(c["chapter"], "")

    headings = {}
    for r in rows:
        if r["depth"] == 0 and r["code"]:
            headings.setdefault(r["code"][:4], re.sub(r"\s+", " ", r["name"]).strip())

    write_csv(OUT / "rows.csv", rows, ["page", "chapter", "code", "code_parts", "mark", "depth", "name", "unit", "subgroup"])
    write_csv(OUT / "codes.csv", codes, ["code", "name", "full_name", "unit", "mark", "heading", "heading_name",
                                          "chapter", "section", "page"])
    write_csv(OUT / "headings.csv", [{"heading": k, "name": v} for k, v in sorted(headings.items())],
              ["heading", "name"])
    write_csv(OUT / "notes.csv", notes, ["kind", "key", "title", "text"])

    # ---------------- checks ----------------
    L = ["# Checks: TN VED 2022 PDF parse", ""]
    seq = [c["code"] for c in codes]
    dup = [k for k, v in Counter(seq).items() if v > 1]
    not_sorted = [(a, b) for a, b in zip(seq, seq[1:]) if b <= a]
    bad_len = Counter(len(r["code"]) for r in rows if r["code"])
    odd = [r for r in rows if r.get("odd")]
    L += [f"- Table rows: {len(rows):,}. Code lengths: {dict(sorted(bad_len.items()))}.",
          f"- 10-digit codes: {len(seq):,}; unique: {len(set(seq)):,}; chapters: {len({c[:2] for c in seq})}.",
          f"- Codes printed twice: {len(dup)} {dup[:10]}",
          f"- Order breaks (a code not greater than the one before): {len(not_sorted)} {not_sorted[:10]}",
          f"- Codes whose own heading row was not found above them: {sum(not c['heading_ok'] for c in codes)} "
          f"{[c['code'] for c in codes if not c['heading_ok']][:10]}",
          f"- Codes with chapter different from their first 2 digits: "
          f"{sum(c['chapter'] != c['code'][:2] for c in codes)}",
          f"- Continuation lines that held code digits (possible missed rows): {len(odd)} "
          f"{[(r['page'], r['odd']) for r in odd[:10]]}",
          f"- Empty names: {sum(not c['name'] for c in codes)}. Marks: {dict(Counter(c['mark'] for c in codes))}.",
          f"- Units: {dict(Counter(c['unit'] for c in codes).most_common(25))}", ""]
    # headings and codes vs the client's headings file and the current customs site list
    xl = {str(r[0]).strip() for r in list(openpyxl.load_workbook(HEADINGS_XLSX, read_only=True)
                                          .worksheets[0].iter_rows(values_only=True))[1:] if r[0]}
    site_codes = {r["KOD"] for r in csv.DictReader(SITE_CODES.open(encoding="utf-8"))} if SITE_CODES.exists() else set()
    site_h = {c[:4] for c in site_codes}
    ph = set(headings) | {c["heading"] for c in codes}
    L += [f"- Headings in PDF: {len(ph):,}. In `ТНВЭД AI позиции.xlsx`: {len(xl):,}; "
          f"only in xlsx: {sorted(xl - ph)[:20]}; only in PDF: {sorted(ph - xl)[:20]}.",
          f"- Headings in the current site list: {len(site_h):,}; only on site: {sorted(site_h - ph)[:20]}; "
          f"only in PDF: {sorted(ph - site_h)[:20]}.",
          f"- 10-digit codes: PDF {len(seq):,}, current site {len(site_codes):,}, both {len(set(seq) & site_codes):,}; "
          f"6-digit groups: PDF {len({c[:6] for c in seq}):,}, site {len({c[:6] for c in site_codes}):,}, "
          f"both {len({c[:6] for c in seq} & {c[:6] for c in site_codes}):,}.", ""]
    # labels
    if LABELS.exists():
        lab = list(csv.DictReader(LABELS.open(encoding="utf-8")))
        lc = {r["code"] for r in lab}
        miss = sorted(lc - set(seq))
        L += [f"- Label codes in the PDF list: {len(lc & set(seq)):,} of {len(lc):,}. Missing: {len(miss)} {miss}", ""]
    L += [f"- Notes blocks: {sum(n['kind'] == 'section' for n in notes)} sections, "
          f"{sum(n['kind'] == 'chapter' for n in notes)} chapters; "
          f"chapters with note text: {sum(1 for n in notes if n['kind'] == 'chapter' and n['text'])}; "
          f"sections with note text: {[n['key'] for n in notes if n['kind'] == 'section' and n['text']]}."]
    (OUT / "CHECKS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
