"""OpenRouter client for all research code: chat, embeddings, cost and usage.

Main calls (see research/CONTRACT.md):

    res = llm.chat(messages, model="openai/gpt-4o", temperature=0, json_schema=None,
                   reasoning=None, provider=None, web_search=None, max_tokens=None, seed=42)
    vecs = llm.embed(texts, model="openai/text-embedding-3-large")
    with llm.usage_scope() as u:
        ...   # u.cost_usd, u.tokens_in, u.tokens_out, u.n_calls, u.n_search

Rules:
- The key comes from os.environ["OPENROUTER_API_KEY"]. If it is not set, the client loads
  the project .env with python-dotenv at run time. No key and no cache entry -> MissingKeyError.
  A cache hit needs no key, so a full re-run from cache works offline.
- Disk cache: processed/cache/<2 hex>/<sha256>.json. Key = sha256 of the canonical JSON of
  {"endpoint", "payload"}. The file stores the request, the response and the usage.
  Pass cache=False to skip it (no read, no write).
- Cache hit: cost_usd = 0 (no money spent). The original cost stays in
  ChatResult.cost_usd_uncached and in Usage.cost_usd_uncached, so the paper can report
  the true cost of a method. Tokens, n_calls and n_search count on cache hits too.
- Retries: exponential backoff with jitter on 408/409/429/5xx, timeouts and connection errors.
  A "Retry-After" header wins when present.
- Cost: response usage.cost when present, else PRICES (dated PRICES_CHECKED), else None.
  A None cost adds 0 to the scope and counts in Usage.n_unknown_cost.
- JSON parse failures are counted in Usage.n_parse_errors and written to raw["_meta"].
- Parameters a model does not take (UNSUPPORTED_PARAMS, e.g. temperature and seed for
  Anthropic Claude 5.x) are removed from the HTTP body. OpenRouter would drop them silently.
  The cache key still uses the request as the caller made it (old cache entries stay valid).
  The removed names are in raw["_meta"]["params_not_sent"]; see unsupported_params(model).

Threads and usage_scope:
- The client is thread-safe (stateless calls, atomic cache writes, locked counters).
- usage_scope() uses a contextvars.ContextVar. Every call made in the same thread (or the same
  context) inside the `with` block adds to the scope. Nested scopes all get the counts.
- A new thread does NOT see the scope of its parent. The runner opens no scope itself: each
  system opens the scope inside predict(), which runs in one worker thread, so it is correct.
- If a system starts its own threads inside one prediction, submit the work with
  submit_in_scope(pool, fn, *args). It copies the current context for each task.

OpenRouter docs used (checked 2026-12-23):
- API overview, response shape (top-level "provider", "usage"): https://openrouter.ai/docs/api/reference/overview
- Usage accounting: https://openrouter.ai/docs/use-cases/usage-accounting
  (usage is now always returned; `usage: {include: true}` is deprecated and has no effect.
  We still send it, as the contract asks; set SEND_USAGE_INCLUDE = False to stop.)
- Web search plugin and web_search_options, url_citation annotations:
  https://openrouter.ai/docs/features/web-search
- Reasoning object (effort / max_tokens / exclude / enabled): https://openrouter.ai/docs/use-cases/reasoning-tokens
- Provider routing (order, allow_fallbacks, ...): https://openrouter.ai/docs/features/provider-routing
- Structured outputs (response_format json_schema): https://openrouter.ai/docs/features/structured-outputs
- Embeddings endpoint (POST /api/v1/embeddings): https://openrouter.ai/docs/api/reference/embeddings
- Prices: public list https://openrouter.ai/api/v1/models and /api/v1/embeddings/models
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import os
import random
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from research.common.paths import CACHE, ROOT

log = logging.getLogger(__name__)

BASE_URL = "https://openrouter.ai/api/v1"
KEY_ENV = "OPENROUTER_API_KEY"
# Direct Google Gemini API (free tier), OpenAI-compatible endpoint.
# Use model ids like "gemini-direct/gemini-3.8-flash". Cost is logged as 0 (free tier).
GEMINI_PREFIX = "gemini-direct/"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_KEY_ENV = "GEMINI_API_KEY"
_OPENROUTER_ONLY = ("usage", "provider", "plugins", "transforms", "reasoning", "web_search_options", "seed")
SEND_USAGE_INCLUDE = True
RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504, 520, 522, 524, 529}

# Request fields a model does not support. Source: "supported_parameters" in the public
# OpenRouter model list (https://openrouter.ai/api/v1/models), checked 2026-12-23.
# Anthropic Claude 5.x lists neither temperature nor seed; older Claude models list no seed.
# OpenRouter accepts such fields but drops them silently (a test call on 2026-12-23 with
# temperature=0, seed=42 on anthropic/claude-sonnet-5.6 returned 200). We do not send them,
# so the logs do not claim a setting that was never applied. First matching pattern wins.
UNSUPPORTED_PARAMS_CHECKED = "2026-12-23"
UNSUPPORTED_PARAMS: list[tuple[re.Pattern, tuple[str, ...]]] = [
    (re.compile(r"^anthropic/claude-[a-z]+-5(\.\d+)?(:[a-z]+)?$"), ("temperature", "top_p", "top_k", "seed")),
    (re.compile(r"^anthropic/"), ("seed",)),
]

# USD per 1M tokens: (input, output). From the public OpenRouter model list.
# These are NOT facts for the paper: the paper reports usage.cost from responses.
PRICES_CHECKED = "2026-12-23"
PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-4o": (2.50, 10.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4.1": (2.00, 8.00),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-5": (1.25, 10.00),
    "openai/gpt-5-mini": (0.25, 2.00),
    "anthropic/claude-sonnet-4.5": (3.00, 15.00),
    "openai/text-embedding-3-large": (0.13, 0.0),
    "openai/text-embedding-3-small": (0.02, 0.0),
    "openai/text-embedding-ada-002": (0.10, 0.0),
    "qwen/qwen3-embedding-8b": (0.01, 0.0),
}


class MissingKeyError(RuntimeError):
    """No OPENROUTER_API_KEY and the answer is not in the cache."""


class LLMError(RuntimeError):
    """The API returned an error that retries did not fix."""

    def __init__(self, msg: str, status: int | None = None, body: Any = None):
        super().__init__(msg)
        self.status = status
        self.body = body


class TransportError(RuntimeError):
    """Network problem (timeout, connection). Always retried."""


# ---------------------------------------------------------------- results and usage

@dataclass
class ChatResult:
    text: str
    parsed: dict | None
    tokens_in: int
    tokens_out: int
    cost_usd: float | None
    latency_s: float
    model: str | None
    provider: str | None
    search_results: list = field(default_factory=list)
    raw: dict = field(default_factory=dict)
    cached: bool = False
    cost_usd_uncached: float | None = None
    reasoning: str | None = None
    n_search: int = 0


@dataclass
class EmbedResult:
    vectors: list[list[float]]
    tokens: int
    cost_usd: float | None
    latency_s: float = 0.0
    model: str | None = None
    cached: bool = False
    cost_usd_uncached: float | None = None


@dataclass
class Usage:
    cost_usd: float = 0.0            # money spent now (cache hits add 0)
    cost_usd_uncached: float = 0.0   # cost as if nothing came from the cache
    tokens_in: int = 0
    tokens_out: int = 0
    n_calls: int = 0
    n_search: int = 0
    n_cached: int = 0
    n_parse_errors: int = 0
    n_unknown_cost: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, *, cost, cost_uncached, tokens_in=0, tokens_out=0, n_search=0,
            cached=False, parse_error=False):
        with self._lock:
            self.n_calls += 1
            self.tokens_in += int(tokens_in or 0)
            self.tokens_out += int(tokens_out or 0)
            self.n_search += int(n_search or 0)
            self.n_cached += int(bool(cached))
            self.n_parse_errors += int(bool(parse_error))
            if cost_uncached is None:
                self.n_unknown_cost += 1
            else:
                self.cost_usd_uncached += float(cost_uncached)
            if cost is not None:
                self.cost_usd += float(cost)

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in (
            "cost_usd", "cost_usd_uncached", "tokens_in", "tokens_out", "n_calls",
            "n_search", "n_cached", "n_parse_errors", "n_unknown_cost")}


_SCOPES: contextvars.ContextVar[tuple[Usage, ...]] = contextvars.ContextVar("llm_usage_scopes", default=())


@contextlib.contextmanager
def usage_scope():
    """Sum every chat/embed call made in this context inside the block."""
    u = Usage()
    token = _SCOPES.set(_SCOPES.get() + (u,))
    try:
        yield u
    finally:
        _SCOPES.reset(token)


def submit_in_scope(pool, fn, *args, **kwargs):
    """pool.submit that keeps the current usage scopes in the worker thread."""
    ctx = contextvars.copy_context()  # one copy per task: a Context can run in one thread at a time
    return pool.submit(ctx.run, fn, *args, **kwargs)


def _record(**kw):
    for u in _SCOPES.get():
        u.add(**kw)


# ---------------------------------------------------------------- transport

# A transport is: transport(method, url, headers, json_body, timeout) -> (status, body_dict, headers_dict)
# It raises TransportError on timeouts and connection errors.
Transport = Callable[[str, str, dict, dict | None, float], tuple[int, Any, dict]]


class HttpxTransport:
    def __init__(self):
        import httpx
        self._httpx = httpx
        self._client = httpx.Client()   # thread-safe connection pool

    def __call__(self, method, url, headers, body, timeout):
        httpx = self._httpx
        try:
            r = self._client.request(method, url, headers=headers, json=body, timeout=timeout)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            raise TransportError(f"{type(e).__name__}: {e}") from e
        try:
            data = r.json()
        except ValueError:
            data = {"_text": r.text[:2000]}
        return r.status_code, data, dict(r.headers)


# ---------------------------------------------------------------- cache

def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def cache_key(endpoint: str, payload: dict) -> str:
    return hashlib.sha256(_canonical({"endpoint": endpoint, "payload": payload}).encode("utf-8")).hexdigest()


class DiskCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self.path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.warning("bad cache file %s, ignored", p)
            return None

    def put(self, key: str, entry: dict) -> None:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False)
        os.replace(tmp, p)  # atomic: safe with many threads


# ---------------------------------------------------------------- helpers

def price_cost(model: str, tokens_in: int, tokens_out: int) -> float | None:
    p = PRICES.get(model)
    if p is None:
        return None
    return (tokens_in * p[0] + tokens_out * p[1]) / 1e6


def parse_json_text(text: str) -> tuple[dict | None, str | None]:
    """Parse model text as a JSON object. Returns (obj, error)."""
    if not text:
        return None, "empty text"
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    candidates = [s] + ([m.group(1).strip()] if m else [])
    i, j = s.find("{"), s.rfind("}")
    if 0 <= i < j:
        candidates.append(s[i:j + 1])
    err = None
    for c in candidates:
        try:
            obj = json.loads(c)
        except ValueError as e:
            err = str(e)
            continue
        if isinstance(obj, dict):
            return obj, None
        err = f"JSON is {type(obj).__name__}, not an object"
    return None, err


def unsupported_params(model: str) -> tuple[str, ...]:
    """Request fields that `model` does not take (they are not sent). Empty tuple if none known."""
    for pat, params in UNSUPPORTED_PARAMS:
        if pat.match(str(model or "")):
            return params
    return ()


def _response_format(json_schema: dict) -> dict:
    if "schema" in json_schema and "name" in json_schema:
        spec = dict(json_schema)
    else:
        spec = {"name": "output", "strict": True, "schema": json_schema}
    return {"type": "json_schema", "json_schema": spec}


def _schema_of(json_schema: dict) -> dict:
    return json_schema["schema"] if "schema" in json_schema and "name" in json_schema else json_schema


def _provider_obj(provider) -> dict | None:
    if provider is None:
        return None
    if isinstance(provider, str):
        provider = [provider]
    if isinstance(provider, (list, tuple)):
        return {"order": list(provider), "allow_fallbacks": False}
    return dict(provider)


def _reasoning_obj(reasoning) -> dict | None:
    if reasoning is None:
        return None
    if isinstance(reasoning, str):
        return {"effort": reasoning}
    if isinstance(reasoning, bool):
        return {"enabled": reasoning}
    return dict(reasoning)


def _web_fields(web_search) -> dict:
    """True -> default web plugin. dict -> plugin options + optional search_context_size."""
    if not web_search:
        return {}
    opts = {} if web_search is True else dict(web_search)
    out: dict = {}
    size = opts.pop("search_context_size", None)
    if size:
        out["web_search_options"] = {"search_context_size": size}
    out["plugins"] = [{"id": "web", **opts}]
    return out


def _content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # list of parts
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def _citations(message: dict) -> list[dict]:
    out = []
    for a in message.get("annotations") or []:
        if isinstance(a, dict) and a.get("type") == "url_citation":
            c = a.get("url_citation") or {}
            out.append({k: c.get(k) for k in ("url", "title", "content", "start_index", "end_index")})
    return out


def _is_format_error(status: int, body: Any) -> bool:
    if status not in (400, 422):
        return False
    s = json.dumps(body, ensure_ascii=False).lower() if body is not None else ""
    return any(w in s for w in ("response_format", "json_schema", "structured output", "structured_output"))


def _body_error(body: Any) -> dict | None:
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        return body["error"]
    return None


# ---------------------------------------------------------------- client

class Client:
    def __init__(self, api_key: str | None = None, transport: Transport | None = None,
                 cache_dir: Path | None = None, base_url: str = BASE_URL, max_retries: int = 6,
                 backoff_base: float = 1.0, backoff_max: float = 60.0, timeout: float = 180.0,
                 sleep: Callable[[float], None] = time.sleep, load_dotenv: bool = True):
        self._api_key = api_key
        self._transport = transport
        self._transport_lock = threading.Lock()
        self.cache = DiskCache(cache_dir or CACHE)
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.timeout = timeout
        self.sleep = sleep
        self.load_dotenv = load_dotenv

    # -- key and transport
    def _key(self, env: str = KEY_ENV) -> str:
        if self._api_key and env == KEY_ENV:
            return self._api_key
        key = os.environ.get(env)
        if not key and self.load_dotenv:
            try:
                from dotenv import load_dotenv
                load_dotenv(ROOT / ".env", override=False)
            except ImportError:
                pass
            key = os.environ.get(env)
        if not key:
            raise MissingKeyError(
                f"{env} is not set and the answer is not in the cache. "
                f"Set it in the environment or in {ROOT / '.env'}.")
        return key

    @staticmethod
    def _route(payload: dict) -> tuple[str, str, dict]:
        """(base_url or '', key env, payload to send). Gemini-direct models go to Google."""
        model = str(payload.get("model", ""))
        if not model.startswith(GEMINI_PREFIX):
            drop = set(unsupported_params(model)) & set(payload)
            body = {k: v for k, v in payload.items() if k not in drop} if drop else payload
            return "", KEY_ENV, body
        body = {k: v for k, v in payload.items() if k not in _OPENROUTER_ONLY}
        body["model"] = model[len(GEMINI_PREFIX):]
        eff = (payload.get("reasoning") or {}).get("effort") if isinstance(payload.get("reasoning"), dict) else None
        if eff:
            body["reasoning_effort"] = eff
        return GEMINI_BASE_URL, GEMINI_KEY_ENV, body

    def _get_transport(self) -> Transport:
        with self._transport_lock:
            if self._transport is None:
                self._transport = HttpxTransport()
            return self._transport

    # -- one HTTP request with retries
    def _post(self, endpoint: str, payload: dict) -> tuple[int, Any, int]:
        """Returns (status, body, attempts). Raises LLMError after the last retry."""
        base, key_env, payload = self._route(payload)
        headers = {
            "Authorization": f"Bearer {self._key(key_env)}",
            "Content-Type": "application/json",
            "X-Title": "tnved-research",
        }
        url = f"{base or self.base_url}/{endpoint}"
        transport = self._get_transport()
        last = None
        for attempt in range(self.max_retries + 1):
            retry_after = None
            try:
                status, body, resp_headers = transport("POST", url, headers, payload, self.timeout)
            except TransportError as e:
                status, body, resp_headers, last = None, None, {}, str(e)
            else:
                err = _body_error(body)
                code = None
                if err is not None:
                    try:
                        code = int(err.get("code"))
                    except (TypeError, ValueError):
                        code = None
                if status == 200 and err is None:
                    return status, body, attempt + 1
                if status == 200 and code is not None:
                    status = code  # OpenRouter can send an error inside a 200 body
                if status not in RETRY_STATUSES:
                    return status, body, attempt + 1   # caller decides (fallback or raise)
                last = f"HTTP {status}: {json.dumps(body, ensure_ascii=False)[:500]}"
                ra = {k.lower(): v for k, v in (resp_headers or {}).items()}.get("retry-after")
                try:
                    retry_after = float(ra) if ra is not None else None
                except ValueError:
                    retry_after = None
            if attempt == self.max_retries:
                break
            wait = retry_after if retry_after is not None else min(
                self.backoff_max, self.backoff_base * 2 ** attempt) * (0.5 + random.random() / 2)
            log.warning("API retry %d/%d in %.1fs: %s", attempt + 1, self.max_retries, wait, last)
            self.sleep(wait)
        raise LLMError(f"API failed after {self.max_retries + 1} attempts: {last}")

    def _cached_or_post(self, endpoint: str, payload: dict, use_cache: bool):
        key = cache_key(endpoint, payload)
        if use_cache:
            hit = self.cache.get(key)
            if hit is not None and "response" in hit:
                return hit["response"], True, 0, key
        status, body, attempts = self._post(endpoint, payload)
        if status != 200:
            raise LLMError(f"OpenRouter HTTP {status}: {json.dumps(body, ensure_ascii=False)[:1000]}",
                           status=status, body=body)
        if use_cache:
            self.cache.put(key, {"endpoint": endpoint, "request": payload, "response": body,
                                 "usage": body.get("usage") if isinstance(body, dict) else None,
                                 "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        return body, False, attempts, key

    # -- chat
    def chat(self, messages: list[dict], model: str = "openai/gpt-4o", temperature: float | None = 0,
             json_schema: dict | None = None, reasoning=None, provider=None, web_search=None,
             max_tokens: int | None = None, seed: int | None = 42, cache: bool = True,
             extra: dict | None = None) -> ChatResult:
        t0 = time.perf_counter()
        payload: dict = {"model": model, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if seed is not None:
            payload["seed"] = seed
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if json_schema is not None:
            payload["response_format"] = _response_format(json_schema)
        if (r := _reasoning_obj(reasoning)) is not None:
            payload["reasoning"] = r
        if (p := _provider_obj(provider)) is not None:
            payload["provider"] = p
        payload.update(_web_fields(web_search))
        if SEND_USAGE_INCLUDE:
            payload["usage"] = {"include": True}
        if extra:
            payload.update(extra)

        fallback = False
        try:
            body, cached, attempts, key = self._cached_or_post("chat/completions", payload, cache)
        except LLMError as e:
            if json_schema is None or not _is_format_error(e.status or 0, e.body):
                raise
            # The model does not take json_schema: ask for json_object and put the schema in the prompt.
            fallback = True
            payload = dict(payload)
            payload["response_format"] = {"type": "json_object"}
            note = ("Answer with one JSON object only. It must follow this JSON schema:\n"
                    + json.dumps(_schema_of(json_schema), ensure_ascii=False))
            payload["messages"] = [{"role": "system", "content": note}] + list(messages)
            body, cached, attempts, key = self._cached_or_post("chat/completions", payload, cache)

        choices = body.get("choices") or []
        if not choices:
            raise LLMError(f"OpenRouter returned no choices: {json.dumps(body, ensure_ascii=False)[:500]}",
                           body=body)
        msg = choices[0].get("message") or {}
        text = _content_text(msg.get("content"))
        usage = body.get("usage") or {}
        tin = int(usage.get("prompt_tokens") or 0)
        tout = int(usage.get("completion_tokens") or 0)
        resp_model = body.get("model") or model
        cost = usage.get("cost")
        cost = float(cost) if cost is not None else price_cost(model, tin, tout)
        if model.startswith(GEMINI_PREFIX):
            cost = 0.0  # Gemini API free tier

        search_results = _citations(msg)
        n_search = 0
        if web_search:
            # OpenRouter reports native searches in usage.server_tool_use_details (seen 2026-12-23;
            # "server_tool_use" kept for older responses). No field: the Exa web plugin ran its one
            # search; a native-search model chose not to search (0).
            stu = usage.get("server_tool_use_details") or usage.get("server_tool_use") or {}
            if stu.get("web_search_requests") is not None:
                n_search = int(stu["web_search_requests"])
            else:
                engine = web_search.get("engine") if isinstance(web_search, dict) else None
                n_search = 0 if engine == "native" else 1

        parsed, perr = None, None
        if json_schema is not None:
            parsed, perr = parse_json_text(text)

        meta = {"cached": cached, "attempts": attempts, "cache_key": key,
                "fallback_json_object": fallback, "parse_error": perr,
                "params_not_sent": sorted(set(unsupported_params(model)) & set(payload)),
                "finish_reason": choices[0].get("finish_reason")}
        raw = dict(body)
        raw["_meta"] = meta
        spent = 0.0 if cached else cost
        _record(cost=spent, cost_uncached=cost, tokens_in=tin, tokens_out=tout,
                n_search=n_search, cached=cached, parse_error=perr is not None)
        return ChatResult(
            text=text, parsed=parsed, tokens_in=tin, tokens_out=tout, cost_usd=spent,
            latency_s=time.perf_counter() - t0, model=resp_model, provider=body.get("provider"),
            search_results=search_results, raw=raw, cached=cached, cost_usd_uncached=cost,
            reasoning=msg.get("reasoning"), n_search=n_search)

    # -- embeddings
    def embed(self, texts: list[str] | str, model: str = "openai/text-embedding-3-large",
              provider=None, cache: bool = True, extra: dict | None = None) -> EmbedResult:
        t0 = time.perf_counter()
        single = isinstance(texts, str)
        payload: dict = {"model": model, "input": [texts] if single else list(texts),
                         "encoding_format": "float"}
        if (p := _provider_obj(provider)) is not None:
            payload["provider"] = p
        if extra:
            payload.update(extra)
        body, cached, attempts, key = self._cached_or_post("embeddings", payload, cache)
        data = sorted(body.get("data") or [], key=lambda d: d.get("index", 0))
        vectors = [d["embedding"] for d in data]
        if len(vectors) != len(payload["input"]):
            raise LLMError(f"embeddings: got {len(vectors)} vectors for {len(payload['input'])} texts",
                           body=body)
        usage = body.get("usage") or {}
        tokens = int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
        cost = usage.get("cost")
        cost = float(cost) if cost is not None else price_cost(model, tokens, 0)
        spent = 0.0 if cached else cost
        _record(cost=spent, cost_uncached=cost, tokens_in=tokens, cached=cached)
        return EmbedResult(vectors=vectors, tokens=tokens, cost_usd=spent,
                           latency_s=time.perf_counter() - t0, model=body.get("model") or model,
                           cached=cached, cost_usd_uncached=cost)


# ---------------------------------------------------------------- module-level API

_default: Client | None = None
_default_lock = threading.Lock()


def get_client() -> Client:
    global _default
    with _default_lock:
        if _default is None:
            _default = Client()
        return _default


def set_client(client: Client | None) -> None:
    """Replace the default client (tests use this with a fake transport)."""
    global _default
    with _default_lock:
        _default = client


def chat(messages, **kwargs) -> ChatResult:
    return get_client().chat(messages, **kwargs)


def embed(texts, **kwargs) -> EmbedResult:
    return get_client().embed(texts, **kwargs)
