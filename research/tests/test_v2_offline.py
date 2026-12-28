"""v2 end to end with a fake LLM and a fake retriever (no network)."""
import json
import sys
import types
import pytest

from research.common.paths import REFERENCE as _REF

pytestmark = pytest.mark.skipif(not (_REF / "explanations.csv").exists(),
                                reason="needs processed/reference/explanations.csv (explanation texts are not released)")

from research.common import reference as R
from research.common.schema import Query


class FakeRes:
    def __init__(self, parsed):
        self.parsed, self.text = parsed, json.dumps(parsed, ensure_ascii=False)


class FakeUsage:
    cost_usd = tokens_in = tokens_out = n_calls = n_search = 0


def make_fake_llm(gold):
    import contextlib
    mod = types.ModuleType("research.common.llm")

    def chat(msgs, json_schema=None, **kw):
        name = json_schema["name"]
        if name == "query_analysis":
            return FakeRes({"product": "x", "material": "", "function": "", "state": "", "missing": ["материал"],
                            "customs_text": "компьютер", "headings": [gold[:4], "9999"]})
        if name == "heading_decision":
            return FakeRes({"reasoning": "r", "headings": [{"heading": gold[:4], "confidence": 0.9},
                                                           {"heading": "0101", "confidence": 0.2}]})
        return FakeRes({"reasoning": "r", "codes": [{"code": gold, "confidence": 0.8}]})

    @contextlib.contextmanager
    def usage_scope():
        yield FakeUsage()

    mod.chat, mod.usage_scope = chat, usage_scope
    mod.submit_in_scope = lambda pool, fn, *a, **k: pool.submit(fn, *a, **k)
    return mod


class FakeRetriever:
    def retrieve(self, text, k):
        return [(c, 1.0) for c in R.codes_in("0101")[:3] + R.codes_in("8471")[:3]]


class FakeExamples:
    def search(self, text, k):
        return [("пример", "8471300000", 1.0)]


def test_v2_end_to_end(monkeypatch):
    gold = "8471500000"
    monkeypatch.setitem(sys.modules, "research.common.llm", make_fake_llm(gold))
    from research.systems.v2 import V2System
    s = V2System(_retriever=FakeRetriever(), _examples=FakeExamples(), n_samples=3, beam=2)
    p = s.predict(Query("p1", "Ноутбук"))
    assert p.error is None, p.error
    assert p.ranked_codes[0] == gold and p.selected_codes[0] == gold
    assert p.extras["candidate_headings"][0] in {"8471", "0101"}
    assert "9999" not in p.extras["llm_headings"]
    assert len(set(p.ranked_codes)) == len(p.ranked_codes)
    assert s.config()["paid"] is True


def test_v2_rejects_test_examples():
    import pytest
    from research.systems.v2 import V2System
    with pytest.raises(ValueError):
        V2System(_retriever=FakeRetriever(), example_split="test")
    with pytest.raises(ValueError):  # test stays refused even in the leak experiment
        V2System(_retriever=FakeRetriever(), example_split="test", leak_experiment=True)
    with pytest.raises(ValueError):  # rewrites of test items only with the explicit flag
        V2System(_retriever=FakeRetriever(), example_split="rw_llm")
    s = V2System(_retriever=FakeRetriever(), example_split="rw_llm", leak_experiment=True)
    assert s.config()["leak_experiment"] is True


def test_aggregate_and_select():
    from research.systems.v2 import aggregate_samples, select_set
    agg = aggregate_samples([[("8471", 0.9), ("8473", 0.3)], [("8473", 0.8)], [("8471", 0.6)]])
    assert agg[0][0] == "8471"
    assert select_set(["a", "b", "c"], {"a": 1.0, "b": 0.6, "c": 0.1}, 0.5, 5) == ["a", "b"]


def test_clip_keeps_exclusions():
    from research.systems.v2 import clip_keep_exclusions
    text = "\n".join(["Общее описание товара номер %d." % i * 5 for i in range(40)]
                     + ["Из данной товарной позиции исключаются: (а) ножи (товарная позиция 8211)."])
    out = clip_keep_exclusions(text, 1500)
    assert "исключаются" in out and len(out) < 1700
    assert clip_keep_exclusions("short", 100) == "short"
