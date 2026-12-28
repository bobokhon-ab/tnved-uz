"""Shared helpers for the baselines B1-B8 (no system is registered here)."""
from __future__ import annotations

import hashlib
import importlib
import json
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from research.common.dense_index import load_codes

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


# ---------- config values from the CLI may arrive as strings ----------
def as_int(v) -> int:
    return int(v)


def as_float(v) -> float:
    return float(v)


def as_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y", "on")
    return bool(v)


def as_opt_str(v):
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "none", "null")):
        return None
    return str(v)


def as_dict(v):
    if v is None or isinstance(v, dict):
        return v
    s = str(v).strip()
    return None if s.lower() in ("", "none", "null") else json.loads(s)


# ---------- LLM client (imported late, so tests can put a fake in sys.modules) ----------
def get_llm():
    return importlib.import_module("research.common.llm")


@contextmanager
def usage(llm=None):
    """llm.usage_scope() when an llm is used, else a scope with zeros."""
    if llm is None:
        yield None
        return
    with llm.usage_scope() as u:
        yield u


def fill_usage(pred, u) -> None:
    if u is None:
        return
    pred.cost_usd = float(getattr(u, "cost_usd", 0.0) or 0.0)
    pred.tokens_in = int(getattr(u, "tokens_in", 0) or 0)
    pred.tokens_out = int(getattr(u, "tokens_out", 0) or 0)
    pred.n_llm_calls = int(getattr(u, "n_calls", 0) or 0)
    pred.n_search_calls = int(getattr(u, "n_search", 0) or 0)
    if hasattr(u, "as_dict"):  # cost_usd_uncached: true cost also when a call came from the cache
        pred.extras["usage"] = u.as_dict()


def params_not_sent(model: str, given: dict) -> list[str]:
    """Set params that the LLM client drops for this model (e.g. temperature/seed on Claude 5.x)."""
    known = getattr(get_llm(), "unsupported_params", lambda m: ())(model)
    return sorted(k for k in known if given.get(k) is not None)


# ---------- prompts ----------
def load_prompt(name: str) -> tuple[str, str]:
    """(text, sha256[:12]) of research/prompts/<name>."""
    text = (PROMPTS / name).read_text(encoding="utf-8")
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def render(template: str, **values) -> str:
    """Replace {{name}} markers (JSON braces in the prompt stay as they are)."""
    out = template
    for k, v in values.items():
        out = out.replace("{{" + k + "}}", str(v))
    return out


def split_prompt(text: str) -> tuple[str, str]:
    """A prompt file has a '### system' part and a '### user' part."""
    m = re.search(r"^### system\s*\n(.*?)^### user\s*\n(.*)\Z", text, flags=re.S | re.M)
    if not m:
        raise ValueError("prompt file needs '### system' and '### user' parts")
    return m.group(1).strip(), m.group(2).strip()


# ---------- code list ----------
@lru_cache(maxsize=1)
def valid_codes() -> frozenset[str]:
    return frozenset(r["code"] for r in load_codes())


@lru_cache(maxsize=1)
def code_names() -> dict[str, str]:
    return {r["code"]: r["full_name"] for r in load_codes()}


# ---------- JSON output parsing ----------
def parse_json_codes(parsed, text: str, key: str = "codes") -> tuple[list, str]:
    """Raw list of code items from structured output, else from JSON in text, else digits in text.

    Returns (items, source) with source in {"parsed", "text_json", "regex", "none"}.
    """
    if isinstance(parsed, dict) and isinstance(parsed.get(key), list):
        return parsed[key], "parsed"
    if text:
        for m in re.finditer(r"\{.*\}", text, flags=re.S):
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get(key), list):
                return obj[key], "text_json"
        found = re.findall(r"(?<!\d)(\d{4}[\s.]?\d{2}[\s.]?\d{3}[\s.]?\d)(?!\d)", text)
        if found:
            return found, "regex"
    return [], "none"


def item_code(item) -> str:
    """A code item may be a string or {"code": ...}; return its digits only."""
    if isinstance(item, dict):
        item = item.get("code", "")
    return re.sub(r"\D", "", str(item))

