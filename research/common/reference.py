"""TN VED 2022 reference package: codes, notes, explanations.

Files (see processed/reference/README.md):
- codes.csv: code, name, full_name, unit, heading, heading_name, chapter, chapter_name, section, section_name
- notes.csv: level (section|chapter), key, title, text
- explanations.csv: level (section|chapter|heading), key, name, text

Keys: section = Roman numeral ("I"), chapter = 2 digits ("01"), heading = 4 digits ("0101").
All loaders read the file once and keep it in memory (functools.cache).
Unknown keys return None (or "" for texts), never raise, so systems can call them freely.
"""
from __future__ import annotations

import csv
from functools import cache

from research.common.paths import REFERENCE

csv.field_size_limit(10**8)


def _read(name: str) -> list[dict]:
    with (REFERENCE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@cache
def codes() -> dict[str, dict]:
    """code -> row of codes.csv (all values are strings)."""
    return {r["code"]: r for r in _read("codes.csv")}


@cache
def all_codes() -> list[str]:
    """All 10-digit codes of 2022, sorted (12,813)."""
    return sorted(codes())


@cache
def code_set() -> frozenset[str]:
    return frozenset(codes())


@cache
def _notes() -> dict[tuple[str, str], dict]:
    return {(r["level"], r["key"]): r for r in _read("notes.csv")}


@cache
def _explanations() -> dict[tuple[str, str], dict]:
    return {(r["level"], r["key"]): r for r in _read("explanations.csv")}


@cache
def _chapter_info() -> dict[str, dict]:
    out = {}
    for r in codes().values():
        out.setdefault(r["chapter"], {"chapter_name": r["chapter_name"], "section": r["section"],
                                      "section_name": r["section_name"]})
    return out


@cache
def _heading_info() -> dict[str, dict]:
    out = {}
    for r in codes().values():
        out.setdefault(r["heading"], {"heading_name": r["heading_name"], "chapter": r["chapter"]})
    return out


def is_valid(code: str) -> bool:
    return code in code_set()


def row(code: str) -> dict | None:
    return codes().get(code)


def name(code: str) -> str | None:
    r = row(code)
    return r["name"] if r else None


def full_name(code: str) -> str | None:
    r = row(code)
    return r["full_name"] if r else None


def heading(code: str) -> str:
    return code[:4]


def chapter(code: str) -> str:
    return code[:2]


def section(code: str) -> str | None:
    """Section (Roman numeral) of a 10-digit code, a heading or a chapter."""
    return section_of_chapter(code[:2])


def section_of_chapter(ch: str) -> str | None:
    i = _chapter_info().get(ch)
    return i["section"] if i else None


def heading_name(h: str) -> str | None:
    i = _heading_info().get(h[:4])
    return i["heading_name"] if i else None


def chapter_name(ch: str) -> str | None:
    i = _chapter_info().get(ch[:2])
    return i["chapter_name"] if i else None


def section_name(sec: str) -> str | None:
    for i in _chapter_info().values():
        if i["section"] == sec:
            return i["section_name"]
    return None


def chapters() -> list[str]:
    return sorted(_chapter_info())


def headings() -> list[str]:
    return sorted(_heading_info())


def codes_in(prefix: str) -> list[str]:
    """All 10-digit codes that start with prefix (chapter, heading, subheading)."""
    return [c for c in all_codes() if c.startswith(prefix)]


# -- notes (section and chapter only)

def notes(level: str, key: str) -> str:
    r = _notes().get((level, key))
    return r["text"] if r else ""


def chapter_notes(ch: str) -> str:
    return notes("chapter", ch[:2])


def section_notes(sec: str) -> str:
    return notes("section", sec)


def notes_for_code(code: str) -> dict[str, str]:
    """{"section": text, "chapter": text} for a code."""
    sec = section(code)
    return {"section": section_notes(sec) if sec else "", "chapter": chapter_notes(code)}


# -- explanations (section, chapter, heading)

def explanation(level: str, key: str) -> str:
    r = _explanations().get((level, key))
    return r["text"] if r else ""


def heading_explanation(h: str) -> str:
    return explanation("heading", h[:4])


def chapter_explanation(ch: str) -> str:
    return explanation("chapter", ch[:2])


def section_explanation(sec: str) -> str:
    return explanation("section", sec)


def explanations_for_code(code: str) -> dict[str, str]:
    sec = section(code)
    return {"section": section_explanation(sec) if sec else "", "chapter": chapter_explanation(code),
            "heading": heading_explanation(code)}
