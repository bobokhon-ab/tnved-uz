"""B9: LLM alone + the real code list (control baseline).

Question: does v2 win only because it shows the model the real 2022 code list?
Step 1: B7 (the LLM alone, same model and prompt as run b7_sonnet56_test; the call comes from the
        disk cache when the settings match). Its ranked 10-digit codes give 6-digit subheadings.
Step 2: the same model chooses among ALL 2022 codes under B7's first `n_prefixes` distinct 6-digit
        subheadings. A subheading with no 2022 code falls back to its 4-digit heading (if it exists).
        No notes, no explanations, no retrieval: only the query and the code list.
ranked_codes = step-2 codes by confidence, then the other subtree codes, then B7's valid codes.
selected_codes = v2's set rule: score >= select_tau x top score, at most max_set.
If step 1 gives no usable subheading, the system returns B7's valid codes (logged as fallback).
"""
from __future__ import annotations

import time

from research.common import reference as R
from research.common.schema import Prediction, Query
from research.systems import register
from research.systems._baseline_utils import (as_float, as_int, fill_usage, get_llm, load_prompt,
                                              params_not_sent, render, split_prompt, usage, valid_codes)
from research.systems.b7_llm_alone import LLMAloneSystem
from research.systems.v2 import CODE_SCHEMA, scored_items, select_set

PROMPT_FILE = "b9_codelist_ru.txt"


def subtree_codes(b7_codes: list[str], n_prefixes: int, valid=None) -> tuple[list[str], list[str]]:
    """B7 codes -> (prefixes used, 2022 codes under them in order). Prefix = 6 digits, or 4 if empty."""
    valid = valid_codes() if valid is None else valid
    prefixes, codes, seen = [], [], set()
    for c in b7_codes:
        if len(prefixes) >= n_prefixes:
            break
        p = c[:6] if any(x in valid for x in R.codes_in(c[:6])) else c[:4]
        if any(p.startswith(q) for q in prefixes):
            continue
        under = [x for x in R.codes_in(p) if x in valid]
        if not under:
            continue
        prefixes.append(p)
        for x in under:
            if x not in seen:
                seen.add(x)
                codes.append(x)
    return prefixes, codes


@register("b9_codelist")
class CodeListSystem:
    name = "b9_codelist"
    paid = True

    def __init__(self, model="anthropic/claude-sonnet-5.6", b7_max_codes=10, n_prefixes=3, max_codes=5,
                 select_tau=0.1, max_set=5, temperature=0, seed=42, max_tokens=None, step1_model=None, _b7=None):
        self.model = str(model)
        # step1_model: model of step 1 (B7); default = model. Run "B9sh": Sonnet step 1 (cached) + Haiku step 2.
        self.step1_model = str(step1_model) if step1_model not in (None, "", "none", "None") else self.model
        self.n_prefixes, self.max_codes = as_int(n_prefixes), as_int(max_codes)
        self.select_tau, self.max_set = as_float(select_tau), as_int(max_set)
        self.temperature = None if temperature is None else float(temperature)
        self.seed = as_int(seed)
        self.max_tokens = None if max_tokens in (None, "", "none", "None") else as_int(max_tokens)
        # step 1 = exactly the B7 test-run settings, so its call is served from the cache
        self.b7 = _b7 or LLMAloneSystem(model=self.step1_model, max_codes=b7_max_codes, temperature=temperature,
                                        seed=seed)
        self.prompt, self.prompt_hash = load_prompt(PROMPT_FILE)
        self.system_t, self.user_t = split_prompt(self.prompt)

    def config(self) -> dict:
        return {"system": self.name, "paid": True, "model": self.model, "step1_model": self.step1_model,
                "n_prefixes": self.n_prefixes,
                "max_codes": self.max_codes, "select_tau": self.select_tau, "max_set": self.max_set,
                "temperature": self.temperature, "seed": self.seed, "max_tokens": self.max_tokens,
                "params_not_sent": params_not_sent(self.model, {"temperature": self.temperature,
                                                                "seed": self.seed}),
                "prompt_file": PROMPT_FILE, "prompt_hash": self.prompt_hash, "step1": self.b7.config(),
                "ranked_codes": "step-2 codes by confidence, then other subtree codes, then B7 valid codes"}

    def messages(self, query: str, codes: list[str]) -> list[dict]:
        lines = "\n".join(f"{c}: {R.full_name(c) or R.name(c) or ''}" for c in codes)
        return [{"role": "system", "content": render(self.system_t, max_codes=self.max_codes)},
                {"role": "user", "content": render(self.user_t, max_codes=self.max_codes, query=query,
                                                   codes=lines)}]

    def predict(self, q: Query) -> Prediction:
        t0 = time.perf_counter()
        extras: dict = {}
        try:
            llm = get_llm()
            with usage(llm) as u:
                p1 = self.b7.predict(q)  # same request as the B7 run -> disk cache
                if p1.error and not p1.ranked_codes:
                    raise RuntimeError(f"step 1 (B7) failed: {p1.error}")
                b7_codes = list(p1.ranked_codes)
                extras["b7_codes"] = b7_codes
                extras["b7_n_invalid"] = p1.extras.get("n_invalid")
                prefixes, codes = subtree_codes(b7_codes, self.n_prefixes)
                extras.update(prefixes=prefixes, n_subtree_codes=len(codes))
                b7_valid = [c for c in b7_codes if c in valid_codes()]
                score: dict[str, float] = {}
                if codes:
                    r2 = llm.chat(self.messages(q.text, codes), model=self.model, temperature=self.temperature,
                                  json_schema=CODE_SCHEMA, max_tokens=self.max_tokens, seed=self.seed)
                    items = scored_items(r2.parsed, "code", set(codes))
                    if len(codes) == 1 and not items:
                        items = [(codes[0], 1.0)]
                    score = dict(items)
                    extras.update(step2_codes=items, reasoning=(r2.parsed or {}).get("reasoning"),
                                  model=r2.model, provider=r2.provider, parsed=r2.parsed is not None)
                else:
                    extras["fallback_b7"] = True
            ranked = sorted(score, key=lambda c: -score[c])
            seen = set(ranked)
            for c in codes + b7_valid:
                if c not in seen:
                    seen.add(c)
                    ranked.append(c)
            selected = select_set(ranked, score, self.select_tau, self.max_set) if score else b7_valid[: self.max_set]
            p = Prediction(q.pair_id, self.name, ranked, selected_codes=selected, extras=extras)
            if not ranked:
                p.error = "no valid code from B7 and no subtree"
            fill_usage(p, u)
        except Exception as e:  # noqa: BLE001
            p = Prediction(q.pair_id, self.name, [], error=f"{type(e).__name__}: {e}", extras=extras)
        p.latency_s = time.perf_counter() - t0
        return p
