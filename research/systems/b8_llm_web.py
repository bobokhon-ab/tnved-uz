"""B8: B7 plus web search (OpenRouter web plugin).

- config `search`: "exa" (OpenRouter's Exa search) or "native" (the provider's own search;
  only some providers have one). `max_results` = results per search (plugin option).
  Optional `search_context_size` (low/medium/high) for native search.
- Every URL, title and snippet the API returns is stored in extras["search_results"].
  Note: OpenRouter returns them as url_citation annotations, i.e. the sources attached to the
  answer; results the model saw but did not cite may be missing. Report this limit.
- Native search (checked 2026-12-23, anthropic/claude-sonnet-5.6 with the JSON schema output):
  OpenRouter returned NO url_citation annotations, so no URL or snippet is logged and leak_flags
  cannot run. The model also decides itself whether to search (n_search can be 0).
  Exa returns `max_results` results with page text on every request.
- Default model is a PLACEHOLDER (see b7_llm_alone).

leak_flags(prediction, query_text, gold) runs at ANALYSIS time only (it reads the gold code;
predict never does). It flags queries whose description, or gold code, appears in the results.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

from research.common import text as T
from research.systems import register
from research.systems._baseline_utils import as_int, as_opt_str
from research.systems.b7_llm_alone import PLACEHOLDER_MODEL, LLMAloneSystem

SEARCH_ENGINES = ("exa", "native")


@register("b8_llm_web")
class LLMWebSystem(LLMAloneSystem):
    name = "b8_llm_web"
    prompt_file = "b8_web_ru.txt"

    def __init__(self, model=PLACEHOLDER_MODEL, search="exa", max_results=5, search_context_size=None,
                 **kw):
        super().__init__(model=model, **kw)
        self.search = str(search)
        if self.search not in SEARCH_ENGINES:
            raise ValueError(f"search must be one of {SEARCH_ENGINES}, not {self.search!r}")
        self.max_results = as_int(max_results)
        self.search_context_size = as_opt_str(search_context_size)

    def web_search(self):
        ws = {"engine": self.search, "max_results": self.max_results}
        if self.search_context_size:
            ws["search_context_size"] = self.search_context_size
        return ws

    def config(self) -> dict:
        c = super().config()
        c.update(system=self.name, web_search=self.web_search(), search=self.search,
                 max_results=self.max_results, search_results_source="url_citation annotations")
        return c


# ---------------------------------------------------------------- analysis helpers

_DIGIT_GAP = re.compile(r"(?<=\d)[\s.\-](?=\d)")


def _result_text(r) -> str:
    if isinstance(r, dict):
        return " ".join(str(r.get(k) or "") for k in ("url", "title", "content", "snippet", "text"))
    return str(r)


def _words(text: str) -> list[str]:
    return [t for t in T.tokenize(text) if not t.isdigit()]


def longest_common_run(a: list[str], b: list[str]) -> int:
    """Length of the longest common contiguous token sequence (dynamic programming)."""
    if not a or not b:
        return 0
    best, prev = 0, [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def gold_in_text(gold: str, text: str) -> bool:
    """Gold 10-digit code in text, also when written with spaces, dots or dashes between digits."""
    joined = _DIGIT_GAP.sub("", text)
    return re.search(rf"(?<!\d){re.escape(gold)}(?!\d)", joined) is not None


def domain(url: str) -> str:
    try:
        host = urlparse(url or "").netloc.lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def leak_flags(prediction, query_text: str, gold: str | None, min_ngram: int = 8,
               min_line_words: int = 5) -> dict:
    """Web-leak flags for one B8 prediction (analysis only).

    - exact_text: the whole description (as words: lowercase, ё->е, no punctuation, no numbers)
      is inside one result.
    - exact_line: one description line with >= min_line_words words is inside one result.
    - max_ngram: longest run of description words (numbers removed) found in one result.
    - text_leak: exact_text or exact_line or max_ngram >= min_ngram.
    - gold_in_results: the gold code appears in any result (URL, title or snippet).
    - gold_and_text_same_result: one result has both the gold code and the text leak.
    - leak: text_leak (the plan's "exact description appears in the search results").
    """
    extras = getattr(prediction, "extras", None) or (prediction.get("extras", {}) if isinstance(prediction, dict) else {})
    results = extras.get("search_results") or []
    # Exact checks compare word sequences (punctuation and numbers ignored), padded with spaces.
    qwords = _words(query_text)
    qnorm = f" {' '.join(qwords)} " if qwords else ""
    lines = [_words(l) for l in (query_text or "").splitlines()]
    lines = [f" {' '.join(w)} " for w in lines if len(w) >= min_line_words]
    out = {"n_results": len(results), "exact_text": False, "exact_line": False, "max_ngram": 0,
           "text_leak": False, "gold_in_results": False, "gold_and_text_same_result": False,
           "leak_urls": [], "gold_urls": []}
    for r in results:
        raw = _result_text(r)
        rwords = _words(raw)
        norm = f" {' '.join(rwords)} "
        url = r.get("url", "") if isinstance(r, dict) else ""
        exact = bool(qnorm) and qnorm in norm
        exact_line = any(l in norm for l in lines)
        run = longest_common_run(qwords, rwords)
        text_hit = exact or exact_line or run >= min_ngram
        gold_hit = bool(gold) and gold_in_text(gold, raw)
        out["exact_text"] |= exact
        out["exact_line"] |= exact_line
        out["max_ngram"] = max(out["max_ngram"], run)
        out["text_leak"] |= text_hit
        out["gold_in_results"] |= gold_hit
        out["gold_and_text_same_result"] |= text_hit and gold_hit
        if text_hit:
            out["leak_urls"].append(url)
        if gold_hit:
            out["gold_urls"].append(url)
    out["leak"] = out["text_leak"]
    out["domains"] = sorted({domain(r.get("url", "")) for r in results if isinstance(r, dict)} - {""})
    return out
