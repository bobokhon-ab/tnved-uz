"""LLM client with a fake transport: no network, no key needed."""
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from research.common import llm


class Fake:
    def __init__(self, responses=None, default=None):
        self.responses = list(responses or [])
        self.default = default
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, method, url, headers, body, timeout):
        with self.lock:
            self.calls.append((url, body, headers))
            if self.responses:
                return self.responses.pop(0)
        return self.default


def chat_body(text="hi", cost=0.001, tin=10, tout=5, annotations=None):
    msg = {"role": "assistant", "content": text}
    if annotations:
        msg["annotations"] = annotations
    return {"id": "x", "model": "openai/gpt-4o", "provider": "OpenAI",
            "choices": [{"message": msg, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": tin, "completion_tokens": tout, "cost": cost}}


def client(tmp_path, fake, **kw):
    return llm.Client(api_key=kw.pop("api_key", "test-key"), transport=fake, cache_dir=tmp_path,
                      sleep=lambda s: None, load_dotenv=False, **kw)


def test_chat_basic_and_cache(tmp_path):
    fake = Fake(default=(200, chat_body(), {}))
    c = client(tmp_path, fake)
    msgs = [{"role": "user", "content": "привет"}]
    with llm.usage_scope() as u:
        r1 = c.chat(msgs)
        r2 = c.chat(msgs)
    assert len(fake.calls) == 1                      # second call from cache
    assert r1.text == "hi" and r1.cost_usd == 0.001 and not r1.cached and r1.provider == "OpenAI"
    assert r2.cached and r2.cost_usd == 0.0 and r2.cost_usd_uncached == 0.001
    assert u.n_calls == 2 and u.n_cached == 1 and u.cost_usd == pytest.approx(0.001)
    assert u.cost_usd_uncached == pytest.approx(0.002) and u.tokens_in == 20 and u.tokens_out == 10
    body = fake.calls[0][1]
    assert body["temperature"] == 0 and body["seed"] == 42 and body["usage"] == {"include": True}
    assert fake.calls[0][0].endswith("/chat/completions")
    c.chat(msgs, cache=False)
    assert len(fake.calls) == 2


def test_cache_hit_needs_no_key(tmp_path, monkeypatch):
    monkeypatch.delenv(llm.KEY_ENV, raising=False)
    fake = Fake(default=(200, chat_body(), {}))
    client(tmp_path, fake).chat([{"role": "user", "content": "a"}])
    r = client(tmp_path, fake, api_key=None).chat([{"role": "user", "content": "a"}])
    assert r.cached


def test_missing_key(tmp_path, monkeypatch):
    monkeypatch.delenv(llm.KEY_ENV, raising=False)
    c = client(tmp_path, Fake(default=(200, chat_body(), {})), api_key=None)
    with pytest.raises(llm.MissingKeyError):
        c.chat([{"role": "user", "content": "a"}])
    with pytest.raises(llm.MissingKeyError):
        c.embed(["a"])


def test_retry_on_429_and_5xx(tmp_path):
    fake = Fake([(429, {"error": {"message": "rate"}}, {"Retry-After": "0"}),
                 (502, {"error": {"message": "bad gateway"}}, {}),
                 (200, {"error": {"code": 503, "message": "overloaded"}}, {}),
                 (200, chat_body("ok"), {})])
    waits = []
    c = llm.Client(api_key="k", transport=fake, cache_dir=tmp_path, sleep=waits.append, load_dotenv=False)
    r = c.chat([{"role": "user", "content": "a"}])
    assert r.text == "ok" and len(fake.calls) == 4 and len(waits) == 3 and r.raw["_meta"]["attempts"] == 4


def test_retry_on_timeout_then_give_up(tmp_path):
    class Boom:
        n = 0

        def __call__(self, *a):
            Boom.n += 1
            raise llm.TransportError("timeout")

    c = client(tmp_path, Boom(), max_retries=2)
    with pytest.raises(llm.LLMError):
        c.chat([{"role": "user", "content": "a"}])
    assert Boom.n == 3


def test_400_not_retried(tmp_path):
    fake = Fake(default=(400, {"error": {"message": "bad model"}}, {}))
    with pytest.raises(llm.LLMError):
        client(tmp_path, fake).chat([{"role": "user", "content": "a"}])
    assert len(fake.calls) == 1


def test_json_schema_and_parse_errors(tmp_path):
    schema = {"type": "object", "properties": {"codes": {"type": "array"}}, "required": ["codes"]}
    fake = Fake([(200, chat_body('```json\n{"codes": ["0101210000"]}\n```'), {}),
                 (200, chat_body("not json"), {})])
    c = client(tmp_path, fake)
    with llm.usage_scope() as u:
        r = c.chat([{"role": "user", "content": "a"}], json_schema=schema)
        bad = c.chat([{"role": "user", "content": "b"}], json_schema=schema)
    assert r.parsed == {"codes": ["0101210000"]}
    rf = fake.calls[0][1]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["schema"] == schema
    assert bad.parsed is None and bad.raw["_meta"]["parse_error"] and u.n_parse_errors == 1


def test_json_object_fallback(tmp_path):
    fake = Fake([(400, {"error": {"message": "response_format json_schema is not supported"}}, {}),
                 (200, chat_body('{"a": 1}'), {})])
    r = client(tmp_path, fake).chat([{"role": "user", "content": "a"}], json_schema={"type": "object"})
    assert r.parsed == {"a": 1} and r.raw["_meta"]["fallback_json_object"]
    assert fake.calls[1][1]["response_format"] == {"type": "json_object"}


def test_web_search_reasoning_provider(tmp_path):
    ann = [{"type": "url_citation", "url_citation": {"url": "https://x.uz", "title": "T", "content": "c",
                                                      "start_index": 0, "end_index": 2}}]
    fake = Fake(default=(200, chat_body(annotations=ann), {}))
    c = client(tmp_path, fake)
    with llm.usage_scope() as u:
        r = c.chat([{"role": "user", "content": "a"}], web_search={"max_results": 3, "search_context_size": "low"},
                   reasoning="high", provider=["openai"])
    b = fake.calls[0][1]
    assert b["plugins"] == [{"id": "web", "max_results": 3}]
    assert b["web_search_options"] == {"search_context_size": "low"}
    assert b["reasoning"] == {"effort": "high"}
    assert b["provider"] == {"order": ["openai"], "allow_fallbacks": False}
    assert r.search_results[0]["url"] == "https://x.uz" and u.n_search == 1 and r.n_search == 1


def test_price_fallback_and_unknown(tmp_path):
    body = chat_body(cost=None, tin=1_000_000, tout=0)
    body["usage"].pop("cost")
    c = client(tmp_path, Fake(default=(200, body, {})))
    assert c.chat([{"role": "user", "content": "a"}], model="openai/gpt-4o").cost_usd == pytest.approx(
        llm.PRICES["openai/gpt-4o"][0])
    with llm.usage_scope() as u:
        r = c.chat([{"role": "user", "content": "a"}], model="unknown/model")
    assert r.cost_usd is None and u.n_unknown_cost == 1 and u.cost_usd == 0


def test_embed(tmp_path):
    body = {"data": [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}],
            "model": "openai/text-embedding-3-large", "usage": {"prompt_tokens": 7, "total_tokens": 7}}
    fake = Fake(default=(200, body, {}))
    c = client(tmp_path, fake)
    with llm.usage_scope() as u:
        e = c.embed(["a", "b"])
        e2 = c.embed(["a", "b"])
    assert e.vectors == [[1.0, 0.0], [0.0, 1.0]] and e.tokens == 7
    assert e.cost_usd == pytest.approx(7 * 0.13 / 1e6) and e2.cached and e2.cost_usd == 0
    assert fake.calls[0][0].endswith("/embeddings") and len(fake.calls) == 1 and u.n_calls == 2


def test_usage_scope_threads_and_nesting(tmp_path):
    fake = Fake(default=(200, chat_body(cost=0.01), {}))
    c = client(tmp_path, fake)

    def work(i):
        with llm.usage_scope() as u:
            c.chat([{"role": "user", "content": f"q{i}"}])
            c.chat([{"role": "user", "content": f"r{i}"}])
        return u.n_calls, u.cost_usd

    with ThreadPoolExecutor(4) as pool:
        res = list(pool.map(work, range(8)))
    assert all(n == 2 and cost == pytest.approx(0.02) for n, cost in res)   # no leak between threads

    with llm.usage_scope() as outer:
        with llm.usage_scope() as inner:
            c.chat([{"role": "user", "content": "n1"}])
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda i: c.chat([{"role": "user", "content": f"t{i}"}]), range(2)))  # not seen
            futs = [llm.submit_in_scope(pool, c.chat, [{"role": "user", "content": f"s{i}"}]) for i in range(3)]
            [f.result() for f in futs]
    assert inner.n_calls == 1 and outer.n_calls == 4


def test_module_level_api(tmp_path):
    fake = Fake(default=(200, chat_body("m"), {}))
    llm.set_client(client(tmp_path, fake))
    try:
        assert llm.chat([{"role": "user", "content": "a"}]).text == "m"
    finally:
        llm.set_client(None)


def test_gemini_direct_route(tmp_path, monkeypatch):
    """gemini-direct/ models go to Google with GEMINI_API_KEY, OpenRouter-only fields removed, cost 0."""
    from research.common import llm
    seen = {}

    def transport(method, url, headers, body, timeout):
        seen.update(url=url, auth=headers["Authorization"], body=body)
        return 200, {"model": body["model"], "choices": [{"message": {"content": "ok"}}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 2}}, {}

    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    c = llm.Client(api_key="or-test", transport=transport, cache_dir=tmp_path, load_dotenv=False)
    r = c.chat([{"role": "user", "content": "hi"}], model="gemini-direct/gemini-3.8-flash",
               reasoning={"effort": "low"}, provider={"order": ["x"]})
    assert seen["url"].startswith(llm.GEMINI_BASE_URL)
    assert seen["auth"] == "Bearer g-test"
    assert seen["body"]["model"] == "gemini-3.8-flash"
    assert "provider" not in seen["body"] and "usage" not in seen["body"] and "reasoning" not in seen["body"]
    assert seen["body"]["reasoning_effort"] == "low"
    assert r.cost_usd == 0.0


def test_unsupported_params_not_sent(tmp_path):
    """Claude 5.x: temperature and seed are not sent (OpenRouter would drop them silently)."""
    assert llm.unsupported_params("anthropic/claude-sonnet-5.6") == ("temperature", "top_p", "top_k", "seed")
    assert llm.unsupported_params("anthropic/claude-haiku-5.5:batch")[0] == "temperature"
    assert llm.unsupported_params("anthropic/claude-sonnet-4.5") == ("seed",)
    assert llm.unsupported_params("deepseek/deepseek-v4.1-flash") == ()
    fake = Fake(default=(200, chat_body(), {}))
    c = client(tmp_path, fake)
    msgs = [{"role": "user", "content": "hi"}]
    r = c.chat(msgs, model="anthropic/claude-sonnet-5.6", temperature=0, seed=42, reasoning="low")
    body = fake.calls[0][1]
    assert "temperature" not in body and "seed" not in body
    assert body["reasoning"] == {"effort": "low"} and body["model"] == "anthropic/claude-sonnet-5.6"
    assert r.raw["_meta"]["params_not_sent"] == ["seed", "temperature"]
    r2 = c.chat(msgs, model="anthropic/claude-sonnet-5.6", temperature=0, seed=42, reasoning="low")
    assert r2.cached and len(fake.calls) == 1       # cache key = the request as the caller made it
    c.chat(msgs, model="deepseek/deepseek-v4.1-flash", temperature=0, seed=42)
    assert fake.calls[1][1]["temperature"] == 0 and fake.calls[1][1]["seed"] == 42


def test_search_count_from_usage(tmp_path):
    """Native search count from usage.server_tool_use_details; none reported -> 0 native, 1 Exa."""
    def body(details=None):
        b = chat_body()
        if details is not None:
            b["usage"]["server_tool_use_details"] = {"web_search_requests": details}
        return b
    fake = Fake(responses=[(200, body(3), {}), (200, body(), {}), (200, body(), {})])
    c = client(tmp_path, fake)
    m = [{"role": "user", "content": "a"}]
    assert c.chat(m, web_search={"engine": "native"}).n_search == 3
    assert c.chat(m + [{"role": "user", "content": "b"}], web_search={"engine": "native"}).n_search == 0
    assert c.chat(m, web_search={"engine": "exa"}).n_search == 1
