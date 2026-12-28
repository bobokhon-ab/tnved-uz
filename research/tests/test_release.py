"""Release builder (scripts/build_release.py): masks, code-only extras, v1 stored outputs, B8 leak flags, split hashes.

Tests on the built release/ folder are skipped when it is missing (it is gitignored; build it with
`uv run python scripts/build_release.py`).
"""
import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "release"
_spec = importlib.util.spec_from_file_location("build_release", ROOT / "scripts" / "build_release.py")
br = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(br)

# extras keys that hold free text, third-party pages or names: never released
TEXT_EXTRAS = {"analysis", "views", "heading_reasoning", "reasoning", "raw_text", "search_results", "expanded_query",
               "improved_query_node3", "node5_query", "notes_text", "explanations_text", "final_explanation",
               "llm_calls", "llm_errors", "model", "provider", "finish_reason", "file", "text", "content", "url",
               "title"}
needs_release = pytest.mark.skipif(not (REL / "CHECKSUMS.sha256").exists(), reason="release/ not built")


def test_engine_numbers_masked():
    t, n = br.mask_vehicle_ids("№ кузова:[VIN], № двиг.: 12345678901234, об. дв. 3982см3")
    assert t == "№ кузова:[VIN], № двиг.: [ENGINE], об. дв. 3982см3" and n == 1


def test_engine_number_list_and_chassis():
    t, _ = br.mask_vehicle_ids("номер двигателя 11122233344, 555666777888, № шасси: ABC1234X567890")
    assert "11122233344" not in t and "555666777888" not in t and "ABC1234X567890" not in t
    assert "[ENGINE]" in t and "[CHASSIS]" in t


def test_other_numbers_kept():
    for s in ["об. дв. 1498см3", "Арт.: 123456789, ОБУВЬ", "Объем двиг. 1600", "ГОСТ 4784-2019"]:
        assert br.mask_vehicle_ids(s) == (s, 0)


def test_masking_is_idempotent():
    t, _ = br.mask_vehicle_ids("№ двиг.: 12345678901234, № шасси: ABC1234X567890")
    assert br.mask_vehicle_ids(t) == (t, 0)


def _walk_keys(v):
    if isinstance(v, dict):
        for k, x in v.items():
            yield k
            yield from _walk_keys(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _walk_keys(x)


def test_slim_prediction_keeps_codes_drops_texts():
    d = {"pair_id": "0064e136bd2e", "system": "v2", "ranked_codes": ["7209169000"], "selected_codes": ["7209169000"],
         "extras": {
             "analysis": {"product": "Сталь"}, "views": ["Сталь холоднокатаная"], "heading_reasoning": "Товар ...",
             "llm_headings": ["7209"], "candidate_headings": ["7209", "7211"], "retrieval_top": ["7209150000"],
             "heading_scores": [["7209", 0.9]], "code_scores": {"7209169000": 0.7},
             "beams": [{"heading": "7209", "codes": [["7209169000", 0.9]], "parsed": True, "reasoning": "Товар ..."}],
             "examples": [["7209169000", 31.2, "Сталь холоднокатаная в рулонах"]],
             "usage": {"cost_usd": 0.01, "note": "text"}, "timings": {"analyze": 5.8},
             "search_results": [{"url": "https://example.org/x", "title": "t", "content": "c"}],
             "n_subtree_codes": 2, "prefixes": ["720916"], "b7_codes": ["7209169000"], "pool": ["7209169000"],
             "model": "anthropic/claude", "provider": "Azure", "raw_text": "7209169000 because ...",
             "file": "631441_tnved_result_20250610_024457.xlsx", "result_msg": "631441", "stored_hit": "True"}}
    ex = br.slim_prediction(d)["extras"]
    assert not (set(_walk_keys(ex)) & TEXT_EXTRAS)
    for k in ("llm_headings", "candidate_headings", "retrieval_top", "heading_scores", "code_scores", "beams",
              "examples", "n_subtree_codes", "prefixes", "b7_codes", "pool", "result_msg", "stored_hit"):
        assert k in ex, k
    assert ex["beams"] == [{"heading": "7209", "codes": [["7209169000", 0.9]], "parsed": True}]
    assert ex["examples"] == [["7209169000", 31.2]]
    assert ex["usage"] == {"cost_usd": 0.01}
    assert "Сталь" not in json.dumps(ex, ensure_ascii=False)


def test_check_code_only_rejects_text():
    br.check_code_only({"codes": [{"code": "7209169000", "valid_2022": True}], "time": "2025-06-10 07:44:57",
                        "parse_source": "parsed", "scores": [22.97, 1]}, "ok")
    for bad in (["Сталь"], {"x": "https://example.org"}, {"Bad Key": 1}, ["123456789012345"]):
        with pytest.raises(SystemExit):
            br.check_code_only(bad, "bad")


def test_v1_value_checks_reject_text():
    assert br._V1_CHECK["codes"].fullmatch("7209169000 7209150000")
    assert not br._V1_CHECK["codes"].fullmatch("7209169000 ноутбук")
    assert not br._V1_CHECK["pair_id"].fullmatch("ноутбук hp")
    assert "text" not in br.V1_KEEP and "file" not in br.V1_KEEP


@needs_release
def test_released_extras_are_code_only():
    for run in br.PRED_RUNS:
        with open(REL / "predictions" / run / "predictions.jsonl", encoding="utf-8") as f:
            for line in f:
                ex = json.loads(line)["extras"]
                assert not (set(_walk_keys(ex)) & TEXT_EXTRAS), run
                assert set(ex) <= set(br.EXTRA_KEYS), run
                br.check_code_only(ex, run)


@needs_release
def test_released_v2_and_b9_extras_present():
    v2 = json.loads((REL / "predictions" / "v2_noex_test" / "predictions.jsonl").open(encoding="utf-8").readline())
    for k in ("beams", "candidate_headings", "llm_headings", "retrieval_top", "heading_scores", "code_scores"):
        assert k in v2["extras"], k
    b9 = json.loads((REL / "predictions" / "b9_codelist_test" / "predictions.jsonl").open(encoding="utf-8").readline())
    for k in ("n_subtree_codes", "prefixes", "b7_codes", "step2_codes"):
        assert k in b9["extras"], k
    b10 = json.loads((REL / "predictions" / "b10_flat_test" / "predictions.jsonl").open(encoding="utf-8").readline())
    assert "pool" in b10["extras"]


def _read(path):
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


_TEXTISH = re.compile(r"https?://|www\.|\.xlsx|[А-Яа-яЁё]|[A-Za-z]{3,}\.[a-z]{2,}")


@needs_release
def test_v1_stored_outputs_slim():
    header, rows = _read(REL / "analysis" / f"{br.V1_NAME}.csv")
    assert header == br.V1_KEEP
    assert not ({"text", "file", "user", "user_id", "chat_id"} & set(header))
    assert len(rows) > 5000 and sum(bool(r["pair_id"]) for r in rows) > 4000
    for r in rows:
        for c, v in r.items():
            assert not _TEXTISH.search(v), (c, v[:40])
    assert sum(1 for _ in open(REL / "analysis" / f"{br.V1_NAME}.jsonl", encoding="utf-8")) == len(rows)


@needs_release
def test_b8_leak_flags_slim():
    header, rows = _read(REL / "analysis" / f"{br.B8_NAME}.csv")
    assert header == br.B8_COLS
    assert not ({"domains", "leak_urls", "gold_urls", "url", "title", "content"} & set(header))
    assert len(rows) == 739
    assert {r["site_group"] for r in rows} <= {"tariff only", "record", "other", "none"}
    assert all((r["site_group"] == "none") == (r["code_leak"] == "False") for r in rows)
    for r in rows:
        for c, v in r.items():
            if c != "site_group":
                assert not _TEXTISH.search(v), (c, v[:40])
    # same groups as runs/_analysis/b8_leak/b8_leak_sites.json, when present
    sites = ROOT / "runs" / "_analysis" / "b8_leak" / "b8_leak_sites.json"
    if sites.exists():
        n = {g["group"]: g["n"] for g in json.loads(sites.read_text(encoding="utf-8"))["rows"]}
        got = {g: sum(r["site_group"] == g for r in rows) for g in ("tariff only", "record", "other")}
        assert got == {"tariff only": n["code leak: tariff only"], "record": n["code leak: record"],
                       "other": n["code leak: other"]}


@needs_release
def test_released_texts_are_masked_and_hashes_documented():
    sc = json.loads((REL / "docs" / "split_hashes.json").read_text(encoding="utf-8"))
    n_tags = 0
    for name in br.DATA_FILES:
        header, rows = _read(REL / "data" / f"{name}.csv")
        for r in rows:
            for col in br.TEXT_COLS & set(header):
                assert br.mask_vehicle_ids(r[col])[1] == 0, (name, r.get("pair_id"))
                n_tags += r[col].count("[ENGINE]") + r[col].count("[CHASSIS]")
        s = sc["splits"][name]
        released = (REL / "data" / f"{name}.csv").read_bytes()
        assert s["released_hash"] == hashlib.sha256(released).hexdigest()[:12]
        assert s["reserialized_internal_equals_internal"] is True
        assert s["rows_differ_from_internal"] == s["items_with_mask"]
        assert (s["internal_hash"] == s["released_hash"]) == (s["masks"] == 0)
    assert n_tags >= sum(s["masks"] for s in sc["splits"].values()) > 0
    card = (REL / "README.md").read_text(encoding="utf-8")
    for name in ("dev", "correction", "test"):
        assert sc["splits"][name]["internal_hash"] in card and sc["splits"][name]["released_hash"] in card
    assert all(r["n_in_released_split"] == r["n"] for r in sc["prediction_runs"].values())


@needs_release
def test_checksums_cover_new_files():
    listed = {line.split("  ", 1)[1].strip() for line in (REL / "CHECKSUMS.sha256").read_text().splitlines()}
    for p in (f"analysis/{br.V1_NAME}.csv", f"analysis/{br.B8_NAME}.csv", "docs/SPLIT_HASHES.md",
              "docs/split_hashes.json"):
        assert p in listed
