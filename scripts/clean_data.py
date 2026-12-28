"""Clean the labeled TN VED data (plan section 4.2).

Reads:  data/input/labeled/*.xlsx   (read only, never changed)
Writes: processed/                  (new folder)
    labeled_clean.csv / .xlsx   one row per unique (normalized text, code) pair
    label_conflicts.csv         texts that have more than one code (dropped, owner approved)
    owner_fixes.csv             log of every owner-approved change to a row
    near_duplicates.csv         texts that differ only in case / punctuation / spaces
    privacy_flags.csv           possible personal data (review, not deleted)
    suspicious_rows.csv         very short or letter-free texts (review, not deleted)
    invalid_rows.csv            rows with a code that is not 10 digits (not in clean set)
    Columns maybe_truncated (raw text 495+ characters: the source cuts texts at 500) and
    code_in_text (the text contains its own code: label leak) mark rows for review.
    DATA_REPORT.md              counts for every step

Rules (plan section 0): raw data read only; drop only empty rows and exact duplicates;
everything else is flagged for owner review. Owner-approved fixes (Dec 22, 2026):
names of sole traders -> "ИП [ФИО]"; a text's own code removed from the text;
texts with more than one code dropped. Company and brand names are product
information, not personal data (owner decision, Dec 22, 2026), so they are not flagged.

Run: uv run -q --no-project --with openpyxl python -I scripts/clean_data.py
"""

from __future__ import annotations

import csv
import hashlib
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "input" / "labeled"
OUT = ROOT / "processed"

CODE_RE = re.compile(r"^\d{10}$")
TRUNC_LEN = 495  # raw texts pile up at 497-500 characters: the source cut them at 500
SPACE_CHARS = dict.fromkeys(map(ord, "\u00a0\u2007\u2009\u202f\u2002\u2003\t"), " ")
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)

# Owner-approved fixes (Dec 22, 2026). Every change is logged to owner_fixes.csv.
ANON_RE = re.compile(r"\b(?:ИП|И\.П\.)\s+[А-ЯЁ][а-яё]+\s+[А-ЯЁ]\.\s?[А-ЯЁ]\.?")
ANON_TEXT = "ИП [ФИО]"


def apply_owner_fixes(code: str, text: str) -> tuple[str, list[str]]:
    notes = []
    new = ANON_RE.sub(ANON_TEXT, text)
    if new != text:
        notes.append("name -> ИП [ФИО]")
    digits = r"\s*".join(code)
    if re.search(digits, new):
        # drop a line that holds only a field number and the code, e.g. "6. 8423900009"
        new = re.sub(rf"(?m)^[ ]*\d{{0,2}}[.)]?[ ]*{digits}[ ]*(\n|$)", "", new)
        new = re.sub(digits, "", new).strip()  # any other place
        notes.append("own code removed")
    return new, notes


# Possible personal data. Company names are NOT flagged (owner decision).
PRIVACY_PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}"),
    "phone": re.compile(
        r"(?<![\w.,])(?:\+?998|\+7|\b8)[\s\-(]*\d{2,3}[\s\-)]*\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?![\w.,])"
    ),
    "telegram": re.compile(r"(?<![\w.])@[A-Za-z][\w]{4,}|t\.me/\w+"),
    "tax_id": re.compile(r"\b(?:ИНН|INN|STIR|СТИР|ПИНФЛ|PINFL|ОГРН|ОГРНИП|КПП)\b\s*[:№N]?\s*\d{5,}", re.I),
    "passport": re.compile(r"паспорт\w*\s*(?:серии|серия|№|N)\s*\w+|\b[A-Z]{2}\s?\d{7}\b", re.I),
    "bank_account": re.compile(r"(?<!\d)\d{20}(?!\d)"),
    # sole trader = a person: "ИП Иванова А.А.", "ИП Иванова Анна"
    "sole_trader": re.compile(r"\b(?:ИП|И\.П\.|ЯТТ)\s+[А-ЯЁA-Z][а-яёa-z]+(?:\s+[А-ЯЁA-Z]\.\s?[А-ЯЁA-Z]\.?|\s+[А-ЯЁ][а-яё]+)?"),
    # person name with initials: "Иванов А.А." or "А.А. Иванов"
    "person_initials": re.compile(
        r"\b[А-ЯЁ][а-яё]{2,}\s+[А-ЯЁ]\.\s?[А-ЯЁ]\.|\b[А-ЯЁ]\.\s?[А-ЯЁ]\.\s?[А-ЯЁ][а-яё]{2,}"
    ),
    "fio_label": re.compile(r"(?<!\[)\bФ\.?И\.?О\.?\b(?!\])"),
    "address": re.compile(r"\bул\.\s?[А-ЯЁA-Z]|\bулица\b|\bпроспект\b|\bкв\.\s?\d|\bквартира\b|\bмахалля\b", re.I),
    # VIN identifies one vehicle (and so its owner); low risk, owner decides
    "vin": re.compile(r"\b(?=[A-HJ-NPR-Z0-9]*\d)(?=[A-HJ-NPR-Z0-9]*[A-HJ-NPR-Z])[A-HJ-NPR-Z0-9]{17}\b"),
}


def norm_code(v) -> str | None:
    """Return the code as a 10-digit string, or None if the cell is empty."""
    if v is None:
        return None
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        if v != v:  # NaN
            return None
        v = int(v) if v.is_integer() else v
    s = str(v).strip().replace(" ", "")
    if not s:
        return None
    if s.isdigit() and len(s) < 10:
        s = s.zfill(10)  # safety step: restore lost leading zeros
    return s


def norm_text(v) -> str:
    """Unicode NFC, unify spaces, collapse spaces in each line, drop empty lines. Case and punctuation kept."""
    if v is None:
        return ""
    s = unicodedata.normalize("NFC", str(v)).translate(ZERO_WIDTH).translate(SPACE_CHARS)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r" {2,}", " ", ln).strip() for ln in s.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def dedup_key(text: str) -> str:
    return " ".join(text.split())


def near_key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def short_id(*parts: str) -> str:
    return hashlib.sha1("\t".join(parts).encode("utf-8")).hexdigest()[:12]


def read_rows():
    """Yield (file, sheet, excel_row, raw_code, raw_text) for every row of every labeled file."""
    for f in sorted(SRC.glob("*.xlsx")):
        wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
        for ws in wb.worksheets:
            for i, row in enumerate(ws.iter_rows(values_only=True), start=1):
                row = list(row) + [None, None]
                yield f.name, ws.title, i, row[0], row[1]
        wb.close()


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def context(text: str, m: re.Match, width: int = 60) -> str:
    s, e = max(0, m.start() - width), min(len(text), m.end() + width)
    return text[s:e].replace("\n", " ⏎ ")


def main() -> int:
    OUT.mkdir(exist_ok=True)
    steps: list[tuple[str, int]] = []
    per_file = Counter()
    headers, empty, invalid, fixes_log = [], [], [], []
    records = []  # (file, sheet, row, code, text)

    for fname, sheet, i, raw_code, raw_text in read_rows():
        code, text = norm_code(raw_code), norm_text(raw_text)
        if not code and not text:
            empty.append((fname, sheet, i))
            continue
        if i == 1 and code and not CODE_RE.match(code) and not str(raw_code).strip()[:1].isdigit():
            headers.append((fname, sheet, str(raw_code), str(raw_text)))
            continue
        per_file[fname] += 1
        if not code or not CODE_RE.match(code) or not text:
            invalid.append([fname, sheet, i, "" if raw_code is None else str(raw_code), text])
            continue
        fixed, notes = apply_owner_fixes(code, text)
        if notes:
            fixes_log.append([fname, sheet, i, code, "; ".join(notes), text, fixed])
            text = fixed
        records.append((fname, sheet, i, code, text, len(str(raw_text))))

    n_raw = sum(per_file.values())
    steps += [("Data rows read (headers and empty rows excluded)", n_raw),
              ("Rows with invalid code or empty text (moved to invalid_rows.csv)", len(invalid)),
              ("Valid rows", len(records)),
              ("Rows changed by owner-approved fixes (owner_fixes.csv; row count kept)", len(fixes_log))]

    # exact duplicates of (normalized text, code)
    pairs: dict[tuple[str, str], dict] = {}
    for fname, sheet, i, code, text, raw_len in records:
        k = (dedup_key(text), code)
        p = pairs.setdefault(k, {"code": code, "text": text, "rows": [], "raw_len": 0})
        p["rows"].append(f"{fname}#{sheet}!{i}")
        p["raw_len"] = max(p["raw_len"], raw_len)
    steps += [("Exact duplicate rows removed", len(records) - len(pairs)),
              ("Unique (text, code) pairs", len(pairs))]

    # per-source unique pairs and cross-file duplicates
    file_pairs = defaultdict(set)
    for k, p in pairs.items():
        for r in p["rows"]:
            file_pairs[r.split("#")[0]].add(k)
    cross_file = sum(1 for p in pairs.values() if len({r.split("#")[0] for r in p["rows"]}) > 1)

    # label conflicts: same normalized text, more than one code
    by_text = defaultdict(list)
    for (tk, code), p in pairs.items():
        by_text[tk].append(p)
    conflict_keys = {tk for tk, ps in by_text.items() if len(ps) > 1}
    conflicts = []
    for tk in sorted(conflict_keys):
        for p in by_text[tk]:
            conflicts.append([short_id(p["code"], tk), short_id(tk), p["code"], len(p["rows"]),
                              "; ".join(p["rows"]), p["text"]])
            fixes_log.append([p["rows"][0], "", "", p["code"], "pair dropped: label conflict", p["text"], ""])
    for tk, code in [k for k in pairs if k[0] in conflict_keys]:  # owner approved: drop
        del pairs[(tk, code)]
    steps.append(("Pairs dropped: same text with more than one code (owner approved)", len(conflicts)))
    steps.append(("Final pairs", len(pairs)))

    # near duplicates: same text after casefold and removing punctuation/spaces, but not exact
    by_near = defaultdict(list)
    for (tk, code), p in pairs.items():
        by_near[near_key(p["text"])].append((tk, p))
    near_rows, near_groups, near_diff_code = [], 0, 0
    for nk, items in by_near.items():
        if len({tk for tk, _ in items}) > 1:
            near_groups += 1
            gid = short_id(nk)
            codes = {p["code"] for _, p in items}
            near_diff_code += len(codes) > 1
            for tk, p in items:
                near_rows.append([gid, short_id(p["code"], tk), p["code"], len(codes) > 1,
                                  "; ".join(p["rows"]), p["text"]])

    # clean table
    clean = []
    for (tk, code), p in sorted(pairs.items(), key=lambda kv: (kv[1]["code"], kv[0][0])):
        srcs = sorted({r.split("#")[0] for r in p["rows"]})
        clean.append({
            "pair_id": short_id(code, tk),
            "group_id": short_id(near_key(p["text"])),  # keep a group in one split
            "code": code,
            "chapter": code[:2],
            "heading": code[:4],
            "subheading": code[:6],
            "text": p["text"],
            "n_chars": len(p["text"]),
            "n_rows": len(p["rows"]),
            "sources": "; ".join(srcs),
            "first_row": p["rows"][0],
            "maybe_truncated": p["raw_len"] >= TRUNC_LEN,
            "code_in_text": code in re.sub(r"\s", "", p["text"]),
        })

    # privacy flags
    flags = []
    flagged_pairs = defaultdict(set)
    for c in clean:
        for cat, pat in PRIVACY_PATTERNS.items():
            for m in pat.finditer(c["text"]):
                flags.append([c["pair_id"], cat, m.group(0), context(c["text"], m), c["sources"]])
                flagged_pairs[cat].add(c["pair_id"])

    # suspicious texts
    suspicious = [[c["pair_id"], c["code"], c["n_chars"],
                   "no letters" if not re.search(r"[^\W\d_]", c["text"]) else "short", c["sources"], c["text"]]
                  for c in clean if c["n_chars"] < 15 or not re.search(r"[^\W\d_]", c["text"])]

    # ---- write files ----
    cols = list(clean[0].keys())
    write_csv(OUT / "labeled_clean.csv", cols, [[c[k] for k in cols] for c in clean])
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "labeled_clean"
    ws.append(cols)
    for c in clean:
        ws.append([c[k] for k in cols])
    for col in ("C", "D", "E", "F"):  # code columns as text, so Excel keeps leading zeros
        for cell in ws[col]:
            cell.number_format = "@"
    wb.save(OUT / "labeled_clean.xlsx")

    write_csv(OUT / "label_conflicts.csv",
              ["pair_id", "text_id", "code", "n_rows", "rows", "text"], conflicts)
    write_csv(OUT / "near_duplicates.csv",
              ["group_id", "pair_id", "code", "group_has_diff_codes", "rows", "text"], near_rows)
    write_csv(OUT / "privacy_flags.csv", ["pair_id", "category", "match", "context", "sources"], flags)
    write_csv(OUT / "suspicious_rows.csv", ["pair_id", "code", "n_chars", "reason", "sources", "text"], suspicious)
    write_csv(OUT / "owner_fixes.csv", ["file_or_row", "sheet", "row", "code", "change", "text_before", "text_after"], fixes_log)
    write_csv(OUT / "invalid_rows.csv", ["file", "sheet", "row", "raw_code", "text"], invalid)

    # ---- report ----
    lens = [c["n_chars"] for c in clean]
    chapters = Counter(c["chapter"] for c in clean)
    codes = Counter(c["code"] for c in clean)
    q = statistics.quantiles(lens, n=20)
    L = [f"# Data report (labeled data)", "",
         f"Generated by `scripts/clean_data.py` on {date.today().isoformat()}. "
         f"Source: `data/input/labeled/` (read only).", "",
         "## Steps", "", "| Step | Rows |", "|---|---|"]
    L += [f"| {s} | {n:,} |" for s, n in steps]
    L += ["", f"- Header rows skipped: {len(headers)}. Empty rows skipped: {len(empty)}.",
          f"- Pairs found in more than one file: {cross_file:,}.",
          "- Normalization: Unicode NFC, special spaces to normal spaces, spaces collapsed in each line, "
          "empty lines removed. Case, punctuation and line breaks kept.", "",
          "## Sources", "", "| File | Data rows | Unique pairs in file |", "|---|---|---|"]
    L += [f"| `{f}` | {per_file[f]:,} | {len(file_pairs[f]):,} |" for f in sorted(per_file)]
    sl = {k for f, ks in file_pairs.items() if "SELF_LEARN" in f for k in ks}
    rest = {k for f, ks in file_pairs.items() if "SELF_LEARN" not in f for k in ks}
    L += ["", f"- `SELF_LEARN_DATASET` pairs: {len(sl):,}. Other pairs: {len(rest):,}. Shared: {len(sl & rest):,}.", "",
          "## Labels", "",
          f"- Unique codes: {len(codes):,}. Codes with one example only: {sum(v == 1 for v in codes.values()):,}.",
          f"- Unique chapters (2 digits): {len(chapters)} of 97. "
          f"Unique headings (4 digits): {len({c['heading'] for c in clean}):,}. "
          f"Unique subheadings (6 digits): {len({c['subheading'] for c in clean}):,}.",
          f"- Texts with more than one code (`label_conflicts.csv`, dropped): {len(conflict_keys)}.",
          f"- Near-duplicate groups (`near_duplicates.csv`): {near_groups} "
          f"({near_diff_code} with different codes).", "",
          "Top 15 chapters:", "", "| Chapter | Pairs | Share |", "|---|---|---|"]
    L += [f"| {ch} | {n} | {n / len(clean):.1%} |" for ch, n in chapters.most_common(15)]
    L += ["", "## Text length (characters)", "",
          f"- Min {min(lens)}, 5% {q[0]:.0f}, median {statistics.median(lens):.0f}, "
          f"mean {statistics.mean(lens):.0f}, 95% {q[-1]:.0f}, max {max(lens)}.",
          f"- Suspicious texts (`suspicious_rows.csv`, under 15 characters or no letters): {len(suspicious)}.",
          f"- Possibly cut off (`maybe_truncated`, raw text {TRUNC_LEN}+ characters): "
          f"{sum(c['maybe_truncated'] for c in clean)}. Raw texts pile up at 497-500 characters, "
          "so the source most likely cut texts at 500 characters.",
          f"- Label leak (`code_in_text`, the text contains its own code) after the fix: "
          f"{sum(c['code_in_text'] for c in clean)}.", "",
          "## Privacy flags (`privacy_flags.csv`)", "",
          "Company and brand names are not flagged (owner decision, Dec 22, 2026). "
          f"Names of sole traders are replaced with `{ANON_TEXT}` before this check.", "",
          "| Category | Matches | Pairs |", "|---|---|---|"]
    fc = Counter(f[1] for f in flags)
    L += [f"| {cat} | {fc[cat]} | {len(flagged_pairs[cat])} |" for cat in PRIVACY_PATTERNS]
    L += ["", f"- Pairs with at least one flag: {len(set().union(*flagged_pairs.values())) if flagged_pairs else 0}.",
          "- The patterns are broad. Expect false positives. The owner reviews them before any release."]
    (OUT / "DATA_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
