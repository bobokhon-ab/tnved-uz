"""Offline tests for the control baselines B9 (LLM + code list) and B10 (flat selection)."""
from __future__ import annotations

from research.systems import b9_codelist, b10_flat

TREE = {
    "847130": ["8471300000"],
    "847141": ["8471410000"],
    "8471": ["8471300000", "8471410000", "8471490000"],
    "850440": ["8504403003", "8504409000"],
    "8504": ["8504403003", "8504409000"],
    "999999": [], "9999": [],
    "123456": [], "1234": ["1234100000"],
}


def fake_codes_in(prefix):
    return TREE.get(prefix, [])


def test_subtree_codes_prefix_order_and_fallback(monkeypatch):
    monkeypatch.setattr(b9_codelist.R, "codes_in", fake_codes_in)
    valid = frozenset(c for v in TREE.values() for c in v)
    # 9999 has no code at all -> skipped; 123456 is empty -> falls back to heading 1234
    pre, codes = b9_codelist.subtree_codes(
        ["9999999999", "8471300000", "8471300009", "1234567890", "8504409000"], 3, valid)
    assert pre == ["847130", "1234", "850440"]
    assert codes == ["8471300000", "1234100000", "8504403003", "8504409000"]


def test_subtree_codes_heading_covers_later_subheadings(monkeypatch):
    monkeypatch.setattr(b9_codelist.R, "codes_in", fake_codes_in)
    valid = frozenset(c for v in TREE.values() for c in v)
    pre, _ = b9_codelist.subtree_codes(["1234567890", "1234100000"], 3, valid)
    assert pre == ["1234"]


def test_flat_pool_retrieval_first_then_heading_codes(monkeypatch):
    monkeypatch.setattr(b10_flat.R, "codes_in", fake_codes_in)
    retrieval = ["8504409000", "0101210000", "8471410000"]
    pool = b10_flat.flat_pool(retrieval, ["8471", "8504"], 50)
    assert pool[:2] == ["8504409000", "8471410000"]          # retrieval order, candidate headings only
    assert set(pool) == {"8504409000", "8471410000", "8471300000", "8471490000", "8504403003"}
    assert b10_flat.flat_pool(retrieval, ["8471", "8504"], 3) == pool[:3]
