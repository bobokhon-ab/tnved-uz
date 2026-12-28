"""B7: LLM alone. No retrieval, no web search.

The model returns a ranked JSON list of up to `max_codes` (10) Uzbek national 10-digit codes.
- Default model "anthropic/claude-sonnet-4.5" is a PLACEHOLDER, not a claim about the best
  current model. Choose the model per run with --config model=... and check it at run time.
- ranked_codes: every 10-digit string the model returned, in its order (duplicates removed),
  valid in the 2022 list or not. Items that are not 10 digits are dropped.
- extras["codes"]: [{"code", "valid_2022"}] per ranked code; extras["n_invalid"] and
  extras["invalid_share"] = share of ranked codes not in the 2022 list; extras["not_10_digits"].
- selected_codes = ranked_codes (the model's list is the returned set).
"""
from __future__ import annotations

import time

from research.common.schema import CODE_RE, Prediction, Query
from research.systems import register
from research.systems._baseline_utils import (as_dict, as_int, as_opt_str, fill_usage, get_llm, item_code,
                                              load_prompt, params_not_sent, parse_json_codes, render, split_prompt,
                                              usage, valid_codes)

SCHEMA = {
    "name": "code_list",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"codes": {"type": "array", "items": {"type": "string"}}},
        "required": ["codes"],
        "additionalProperties": False,
    },
}
PLACEHOLDER_MODEL = "anthropic/claude-sonnet-4.5"


def parse_code_list(parsed, text: str, max_codes: int, valid=None) -> tuple[list[str], dict]:
    """Model output -> (ranked 10-digit codes, info with validity flags)."""
    valid = valid_codes() if valid is None else valid
    items, source = parse_json_codes(parsed, text)
    ranked, bad, seen = [], [], set()
    for it in items:
        c = item_code(it)
        if not CODE_RE.match(c):
            bad.append(str(it.get("code", it) if isinstance(it, dict) else it))
            continue
        if c not in seen:
            seen.add(c)
            ranked.append(c)
    ranked = ranked[:max_codes]
    flags = [{"code": c, "valid_2022": c in valid} for c in ranked]
    n_inv = sum(not f["valid_2022"] for f in flags)
    info = {"parse_source": source, "n_raw": len(items), "codes": flags, "n_invalid": n_inv,
            "invalid_share": (n_inv / len(ranked)) if ranked else None, "not_10_digits": bad}
    return ranked, info


def _opt_obj(v):
    return as_dict(v) if str(v).strip().startswith("{") else as_opt_str(v)


@register("b7_llm_alone")
class LLMAloneSystem:
    name = "b7_llm_alone"
    paid = True
    prompt_file = "b7_alone_ru.txt"

    def __init__(self, model=PLACEHOLDER_MODEL, max_codes=10, temperature=0, reasoning=None,
                 provider=None, max_tokens=None, seed=42):
        self.model, self.max_codes = str(model), as_int(max_codes)
        self.temperature = None if as_opt_str(temperature) is None else float(temperature)
        self.reasoning, self.provider = _opt_obj(reasoning), _opt_obj(provider)
        self.max_tokens = as_int(max_tokens) if as_opt_str(max_tokens) else None
        self.seed = as_int(seed)
        self.prompt, self.prompt_hash = load_prompt(self.prompt_file)
        self.system_t, self.user_t = split_prompt(self.prompt)

    def config(self) -> dict:
        return {"system": self.name, "paid": True, "model": self.model,
                "model_is_placeholder_default": self.model == PLACEHOLDER_MODEL,
                "max_codes": self.max_codes, "temperature": self.temperature, "reasoning": self.reasoning,
                "provider": self.provider, "max_tokens": self.max_tokens, "seed": self.seed,
                "params_not_sent": self.params_not_sent(),
                "prompt_file": self.prompt_file, "prompt_hash": self.prompt_hash, "web_search": None,
                "ranked_codes": "all 10-digit codes from the model, valid or not; validity in extras"}

    def params_not_sent(self) -> list[str]:
        """Set params the client drops for this model (e.g. temperature/seed on Claude 5.x)."""
        return params_not_sent(self.model, {"temperature": self.temperature, "seed": self.seed})

    def messages(self, query: str) -> list[dict]:
        return [{"role": "system", "content": render(self.system_t, max_codes=self.max_codes)},
                {"role": "user", "content": render(self.user_t, max_codes=self.max_codes, query=query)}]

    def web_search(self):
        return None

    def predict(self, q: Query) -> Prediction:
        t0 = time.perf_counter()
        extras: dict = {}
        try:
            llm = get_llm()
            with usage(llm) as u:
                res = llm.chat(self.messages(q.text), model=self.model, temperature=self.temperature,
                               json_schema=SCHEMA, reasoning=self.reasoning, provider=self.provider,
                               web_search=self.web_search(), max_tokens=self.max_tokens, seed=self.seed)
            ranked, info = parse_code_list(res.parsed, res.text, self.max_codes)
            extras.update(info, model=res.model, provider=res.provider, raw_text=res.text,
                          finish_reason=((getattr(res, "raw", None) or {}).get("_meta") or {}).get("finish_reason"))
            if self.web_search() is not None:
                extras["search_results"] = list(res.search_results or [])
                extras["n_search_reported"] = int(getattr(res, "n_search", 0) or 0)
            p = Prediction(q.pair_id, self.name, ranked, selected_codes=list(ranked), extras=extras)
            if not ranked:
                p.error = f"no 10-digit code in model output (parse_source={info['parse_source']})"
            fill_usage(p, u)
        except Exception as e:  # noqa: BLE001
            p = Prediction(q.pair_id, self.name, [], error=f"{type(e).__name__}: {e}", extras=extras)
        p.latency_s = time.perf_counter() - t0
        return p
