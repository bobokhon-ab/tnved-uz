"""Offline tests for the baselines (no network, no model download, no paid call)."""
from __future__ import annotations

import contextlib
import sys
import types

import numpy as np
import pytest

from research.common import text as T
from research.common.schema import Prediction, Query

# Toy code list: same columns as processed/reference/codes.csv.
TOY = [
    {"code": "6202400000", "name": "из химических нитей", "full_name": "Пальто женские : из химических нитей",
     "heading_name": "Пальто", "chapter_name": "ОДЕЖДА"},
    {"code": "8539510000", "name": "модули", "full_name": "Лампы электрические : светодиодные модули",
     "heading_name": "Лампы", "chapter_name": "МАШИНЫ"},
    {"code": "0101210000", "name": "племенные", "full_name": "Лошади живые : чистопородные племенные животные",
     "heading_name": "Лошади", "chapter_name": "ЖИВОТНЫЕ"},
    {"code": "8471300000", "name": "портативные", "full_name": "Машины вычислительные портативные массой не более 10 кг",
     "heading_name": "Машины", "chapter_name": "МАШИНЫ"},
]
TOY_CODES = frozenset(r["code"] for r in TOY)


# ---------------------------------------------------------------- fakes
class FakeUsage:
    def __init__(self):
        self.cost_usd, self.tokens_in, self.tokens_out, self.n_calls, self.n_search = 0.0, 0, 0, 0, 0


class FakeLLM(types.ModuleType):
    """Stands in for research.common.llm: returns a fixed ChatResult-like object."""

    def __init__(self, parsed=None, text="", search_results=None, fail=False):
        super().__init__("research.common.llm")
        self.parsed, self.text, self.search_results, self.fail = parsed, text, search_results or [], fail
        self.calls = []
        self._scopes = []

    @contextlib.contextmanager
    def usage_scope(self):
        u = FakeUsage()
        self._scopes.append(u)
        try:
            yield u
        finally:
            self._scopes.pop()

    def chat(self, messages, **kw):
        self.calls.append({"messages": messages, **kw})
        if self.fail:
            raise RuntimeError("boom")
        for u in self._scopes:
            u.cost_usd += 0.01
            u.tokens_in += 100
            u.tokens_out += 20
            u.n_calls += 1
            u.n_search += 1 if kw.get("web_search") else 0
        return types.SimpleNamespace(text=self.text, parsed=self.parsed, model=kw.get("model"), provider="fake",
                                     search_results=self.search_results, n_search=1 if kw.get("web_search") else 0)

    def embed(self, texts, model=None):
        rng = np.random.default_rng(len(texts))
        vecs = []
        for t in texts:  # deterministic bag-of-characters vectors
            v = np.zeros(64)
            for ch in t.lower():
                v[ord(ch) % 64] += 1
            vecs.append(v + rng.normal(0, 1e-6, 64))
        return types.SimpleNamespace(vectors=vecs, tokens=10 * len(texts), cost_usd=0.0)


@pytest.fixture
def fake_llm(monkeypatch):
    def make(**kw):
        f = FakeLLM(**kw)
        monkeypatch.setitem(sys.modules, "research.common.llm", f)
        return f
    return make


class FakeRetriever:
    def __init__(self, codes):
        self.codes = codes

    def retrieve(self, text, k=None):
        return [(c, 1.0 / (i + 1)) for i, c in enumerate(self.codes[:k])]

    def config(self):
        return {"fake": True}


# ---------------------------------------------------------------- text
def test_text_normalize_and_lemmas():
    assert T.normalize("  Ёлка  ЗЕЛЁНАЯ ") == "елка зеленая"
    assert T.analyze("Пальто женские трикотажные, 9 шт", norm="lemma") == ["пальто", "женский", "трикотажный"]
    assert "9" in T.analyze("9 пальто", drop_numbers=False)
    stems = T.analyze("женские пальто", norm="stem")
    assert stems[0].startswith("женск")


# ---------------------------------------------------------------- B1
def test_bm25_toy():
    from research.systems.b1_bm25 import BM25System

    s = BM25System(rows=TOY, k=3, select_k=2)
    p = s.predict(Query("q1", "ПАЛЬТО ЖЕНСКОЕ из химической нити"))
    assert p.error is None
    assert p.ranked_codes[0] == "6202400000"
    assert len(p.selected_codes) <= 2
    assert s.predict(Query("q2", "портативный компьютер массой 2 кг")).ranked_codes[0] == "8471300000"
    assert s.predict(Query("q3", "123 456")).ranked_codes == []  # numbers only -> no tokens
    assert s.config()["paid"] is False

    st = BM25System(rows=TOY, norm="stem")
    assert st.predict(Query("q4", "светодиодный модуль")).ranked_codes[0] == "8539510000"


# ---------------------------------------------------------------- dense index (fake API backend)
def test_dense_index_api_cache(fake_llm, tmp_path, monkeypatch):
    import research.common.dense_index as D

    monkeypatch.setattr(D, "INDEXES", tmp_path)
    f = fake_llm()
    calls = []
    real_embed = f.embed
    f.embed = lambda texts, model=None: calls.append(len(texts)) or real_embed(texts, model)
    ix = D.DenseIndex(model="fake/emb", backend="api", rows=TOY, api_batch=3)
    assert calls == []  # lazy: no paid call before the first search (runner spend guard)
    assert ix.config()["n_codes"] == 4
    assert ix.matrix.shape == (4, 64)
    assert calls == [3, 1]
    assert np.allclose(np.linalg.norm(ix.matrix, axis=1), 1.0)
    assert ix.cache_path.exists() and ix.cache_path.name.startswith("emb_fake_emb_")
    hits = ix.search(TOY[2]["full_name"], k=2)
    assert hits[0][0] == "0101210000"
    ix2 = D.DenseIndex(model="fake/emb", backend="api", rows=TOY)
    assert ix2.matrix.shape == (4, 64) and ix2.build_info["cache"] == "hit"
    ix3 = D.DenseIndex(model="fake/emb", backend="api", rows=TOY, template="name")
    assert ix3.cache_path != ix.cache_path  # template change -> new cache file
    assert D.default_prefixes("intfloat/multilingual-e5-large") == ("query: ", "passage: ")


# ---------------------------------------------------------------- B3 RRF
def test_rrf_math():
    from research.systems.b3_hybrid import rrf

    out = dict(rrf([["a", "b"], ["b", "c"]], k=60))
    assert out["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert out["a"] == pytest.approx(1 / 61)
    assert out["c"] == pytest.approx(1 / 62)
    assert [c for c, _ in rrf([["a", "b"], ["b", "c"]], k=60)] == ["b", "a", "c"]
    # tie: a and x both 1/61 -> sorted by best rank, then code
    assert [c for c, _ in rrf([["a"], ["x"]], k=60)] == ["a", "x"]
    w = dict(rrf([["a"], ["b"]], k=0, weights=[2.0, 1.0]))
    assert w == {"a": 2.0, "b": 1.0}


# ---------------------------------------------------------------- B5
def test_b5_selection_parsing(fake_llm):
    from research.systems.b5_llm_select import LLMSelectSystem, parse_selection

    cands = ["6202400000", "8539510000", "0101210000"]
    ranked, info = parse_selection({"codes": ["8539 51 000 0", "9999999999", "6202400000", "8539510000"]},
                                   "", cands, max_codes=10)
    assert ranked == ["8539510000", "6202400000"]
    assert info["dropped_not_in_candidates"] == ["9999999999"]
    ranked, info = parse_selection(None, 'вот ответ: {"codes": ["0101210000"]}', cands, 10)
    assert ranked == ["0101210000"] and info["parse_source"] == "text_json"

    f = fake_llm(parsed={"codes": ["0101210000", "6202400000", "1234567890"]})
    s = LLMSelectSystem(model="test/model", _retriever=FakeRetriever(cands), max_codes=1)
    p = s.predict(Query("q", "лошадь племенная", gold="0101210000"))
    assert p.ranked_codes == ["0101210000"] and p.selected_codes == ["0101210000"]
    assert p.extras["candidates"] == cands
    assert p.cost_usd == pytest.approx(0.01) and p.n_llm_calls == 1
    user = f.calls[0]["messages"][1]["content"]
    assert "6202400000: " in user and "лошадь племенная" in user
    assert "{{" not in user and "{{" not in f.calls[0]["messages"][0]["content"]
    assert f.calls[0]["json_schema"]["schema"]["required"] == ["codes"]
    assert s.config()["paid"] is True and len(s.config()["prompt_hash"]) == 12


def test_b5_error_does_not_raise(fake_llm):
    from research.systems.b5_llm_select import LLMSelectSystem

    fake_llm(fail=True)
    s = LLMSelectSystem(_retriever=FakeRetriever(["6202400000"]))
    p = s.predict(Query("q", "x"))
    assert p.ranked_codes == [] and "boom" in p.error


# ---------------------------------------------------------------- B7
def test_b7_parsing_and_validity(fake_llm):
    from research.systems.b7_llm_alone import LLMAloneSystem, parse_code_list

    ranked, info = parse_code_list({"codes": ["8539 51 000 0", "8539519009", "853951", "8539510000"]}, "",
                                   10, valid=TOY_CODES)
    assert ranked == ["8539510000", "8539519009"]
    assert info["codes"] == [{"code": "8539510000", "valid_2022": True},
                             {"code": "8539519009", "valid_2022": False}]
    assert info["n_invalid"] == 1 and info["invalid_share"] == 0.5
    assert info["not_10_digits"] == ["853951"]
    ranked, info = parse_code_list(None, "Код: 6202 40 000 0, или 8471.30.000.0", 10, valid=TOY_CODES)
    assert ranked == ["6202400000", "8471300000"] and info["parse_source"] == "regex"

    f = fake_llm(parsed={"codes": [str(i) * 10 for i in range(10)] + ["6202400000"]})
    s = LLMAloneSystem(model="test/model")
    p = s.predict(Query("q", "пальто"))
    assert len(p.ranked_codes) == 10  # capped at max_codes
    assert f.calls[0]["web_search"] is None
    assert "search_results" not in p.extras
    assert s.config()["model_is_placeholder_default"] is False
    assert LLMAloneSystem().config()["model_is_placeholder_default"] is True


# ---------------------------------------------------------------- B8
def test_b8_web_and_leak_flags(fake_llm):
    from research.systems.b8_llm_web import LLMWebSystem, gold_in_text, leak_flags

    results = [
        {"url": "https://www.ifcg.ru/kb/tnved/6202400000/", "title": "6202 40 000 0",
         "content": "Пальто женские трикотажные из искусственных волокон, бренд New Yorker — код 6202 40 000 0"},
        {"url": "https://alta.ru/tnved/", "title": "ТН ВЭД", "content": "Справочник кодов"},
    ]
    f = fake_llm(parsed={"codes": ["6202400000"]}, search_results=results)
    s = LLMWebSystem(model="test/model", search="native", max_results=3)
    q = Query("q", "ПАЛЬТО ЖЕНСКИЕ, ТРИКОТАЖНЫЕ ИЗ ИСКУССТВЕННЫХ ВОЛОКОН\nкол. 9 шт", gold="6202400000")
    p = s.predict(q)
    assert f.calls[0]["web_search"] == {"engine": "native", "max_results": 3}
    assert p.extras["search_results"] == results and p.n_search_calls == 1
    assert p.ranked_codes == ["6202400000"]
    with pytest.raises(ValueError):
        LLMWebSystem(search="google")

    fl = leak_flags(p, q.text, q.gold, min_ngram=5)
    assert fl["exact_line"] and fl["text_leak"] and fl["leak"]
    assert fl["max_ngram"] >= 6
    assert fl["gold_in_results"] and fl["gold_and_text_same_result"]
    assert fl["domains"] == ["alta.ru", "ifcg.ru"]
    assert fl["leak_urls"] == [results[0]["url"]]

    clean = Prediction("q", "b8_llm_web", [], extras={"search_results": [results[1]]})
    fl2 = leak_flags(clean, q.text, q.gold)
    assert not fl2["leak"] and not fl2["gold_in_results"] and fl2["max_ngram"] == 0

    assert gold_in_text("8539511014", "код 8539.51.101.4")
    assert not gold_in_text("8539511014", "85395110149")


def test_paid_flags_for_runner_guard():
    """The runner checks the class attribute `paid` before init, then config()["paid"]."""
    from research.systems.b1_bm25 import BM25System
    from research.systems.b2_dense import DenseSystem
    from research.systems.b3_hybrid import HybridSystem
    from research.systems.b4_rerank import RerankSystem
    from research.systems.b5_llm_select import LLMSelectSystem
    from research.systems.b7_llm_alone import LLMAloneSystem
    from research.systems.b8_llm_web import LLMWebSystem

    for cls in (BM25System, DenseSystem, HybridSystem, RerankSystem):
        assert getattr(cls, "paid", False) is False  # may be free (local backend)
    for cls in (LLMSelectSystem, LLMAloneSystem, LLMWebSystem):
        assert cls.paid is True


def test_b8_with_real_llm_client_fake_transport(tmp_path):
    """B8 through Phase B's real llm.Client (fake transport: no network, no key, no cost)."""
    llm = pytest.importorskip("research.common.llm")
    from research.systems.b8_llm_web import LLMWebSystem

    sent = []

    def transport(method, url, headers, body, timeout):
        sent.append(body)
        return 200, {
            "model": body["model"], "provider": "FakeProvider",
            "choices": [{"finish_reason": "stop", "message": {
                "content": '{"codes": ["6202 40 000 0", "6202400001"]}',
                "annotations": [{"type": "url_citation", "url_citation": {
                    "url": "https://ifcg.ru/x", "title": "t", "content": "пальто женские", "start_index": 0,
                    "end_index": 1}}]}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10, "cost": 0.002,
                      "server_tool_use": {"web_search_requests": 2}},
        }, {}

    llm.set_client(llm.Client(api_key="test", transport=transport, cache_dir=tmp_path, load_dotenv=False))
    try:
        s = LLMWebSystem(model="test/model", search="exa", max_results=4)
        p = s.predict(Query("q", "пальто"))
    finally:
        llm.set_client(None)
    assert p.error is None, p.error
    assert sent[0]["plugins"] == [{"id": "web", "engine": "exa", "max_results": 4}]
    assert sent[0]["response_format"]["type"] == "json_schema"
    assert p.ranked_codes[0] == "6202400000"
    assert p.extras["search_results"][0]["url"] == "https://ifcg.ru/x"
    assert p.n_search_calls == 2 and p.cost_usd == pytest.approx(0.002) and p.n_llm_calls == 1


def test_b7_config_names_params_not_sent():
    """Claude 5.x takes no temperature/seed: config() says they are not sent."""
    pytest.importorskip("research.common.llm")
    from research.systems.b7_llm_alone import LLMAloneSystem

    assert LLMAloneSystem(model="anthropic/claude-sonnet-5.6").config()["params_not_sent"] == ["seed", "temperature"]
    assert LLMAloneSystem(model="anthropic/claude-sonnet-5.6", temperature="none").config()["params_not_sent"] == ["seed"]
    assert LLMAloneSystem(model="deepseek/deepseek-v4.1-flash").config()["params_not_sent"] == []


def test_b5_config_params_not_sent_and_usage_extras(fake_llm):
    """B5 config names dropped params; predictions keep the usage dict and the finish reason."""
    pytest.importorskip("research.common.llm")
    from research.systems._baseline_utils import fill_usage
    from research.systems.b5_llm_select import LLMSelectSystem

    s = LLMSelectSystem(model="anthropic/claude-sonnet-5.6", _retriever=FakeRetriever(["6202400000"]))
    assert s.config()["params_not_sent"] == ["seed", "temperature"]
    s2 = LLMSelectSystem(model="deepseek/deepseek-v4.1-flash", _retriever=FakeRetriever(["6202400000"]))
    assert s2.config()["params_not_sent"] == []
    p = Prediction("q", "x", [])
    u = types.SimpleNamespace(cost_usd=0.0, tokens_in=1, tokens_out=1, n_calls=1, n_search=0,
                              as_dict=lambda: {"cost_usd": 0.0, "cost_usd_uncached": 0.02, "n_cached": 1})
    fill_usage(p, u)
    assert p.extras["usage"]["cost_usd_uncached"] == 0.02
    fake_llm(parsed={"codes": ["6202400000"]})
    p = s2.predict(Query("q", "x"))
    assert "finish_reason" in p.extras and p.error is None
