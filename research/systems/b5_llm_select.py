"""B5: retrieve top-50, then an LLM picks and ranks codes from the candidate list only.

- Retriever: config `retriever` in {"b3_hybrid", "b4_rerank"}; settings for it go in keys with
  the prefix `ret_` (e.g. ret_dense_backend=local, ret_dense_model=BAAI/bge-m3).
- No rule documents (notes, explanations) in the prompt: only the query and the candidates.
- Prompt: research/prompts/b5_select_ru.txt (Russian). JSON schema output {"codes": [...]}.
- Candidates appear in retrieval order, as "code: full_name".
- ranked_codes = the model's ranking only (codes outside the candidate list are dropped and
  logged in extras). selected_codes = the same list: the model's chosen set is the dynamic-k set.
  The retrieval order is NOT appended, so Hit@k for k > set size counts only the model's codes.
"""
from __future__ import annotations

import time

from research.common.dense_index import DEFAULT_TEMPLATE, code_texts, load_codes, resolve_template
from research.common.schema import Prediction, Query
from research.systems import register
from research.systems._baseline_utils import (as_dict, as_int, as_opt_str, fill_usage, get_llm, item_code,
                                              load_prompt, params_not_sent, parse_json_codes, render, split_prompt,
                                              usage)

PROMPT_FILE = "b5_select_ru.txt"
SCHEMA = {
    "name": "code_selection",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"codes": {"type": "array", "items": {"type": "string"}}},
        "required": ["codes"],
        "additionalProperties": False,
    },
}


def parse_selection(parsed, text: str, candidates: list[str], max_codes: int) -> tuple[list[str], dict]:
    """Model output -> ranked codes from the candidate list, plus parse info."""
    items, source = parse_json_codes(parsed, text)
    allowed = set(candidates)
    ranked, dropped, seen = [], [], set()
    for it in items:
        c = item_code(it)
        if c in seen:
            continue
        seen.add(c)
        (ranked if c in allowed else dropped).append(c)
    info = {"parse_source": source, "n_raw": len(items), "dropped_not_in_candidates": dropped,
            "truncated": max(0, len(ranked) - max_codes)}
    return ranked[:max_codes], info


@register("b5_llm_select")
class LLMSelectSystem:
    name = "b5_llm_select"
    paid = True

    def __init__(self, model="openai/gpt-4o", retriever="b3_hybrid", n=50, max_codes=10,
                 candidate_template=DEFAULT_TEMPLATE, temperature=0, reasoning=None, provider=None,
                 max_tokens=None, seed=42, _retriever=None, **ret_config):
        # model default is a placeholder (the v1 model); set the real model per run with --config.
        self.model, self.retriever_name = str(model), str(retriever)
        self.n, self.max_codes = as_int(n), as_int(max_codes)
        self.candidate_template = str(candidate_template)
        self.temperature = None if as_opt_str(temperature) is None else float(temperature)
        self.reasoning = as_dict(reasoning) if str(reasoning).strip().startswith("{") else as_opt_str(reasoning)
        self.provider = as_dict(provider) if str(provider).strip().startswith("{") else as_opt_str(provider)
        self.max_tokens = as_int(max_tokens) if as_opt_str(max_tokens) else None
        self.seed = as_int(seed)
        self.prompt, self.prompt_hash = load_prompt(PROMPT_FILE)
        self.system_t, self.user_t = split_prompt(self.prompt)
        self.names = dict(zip((r["code"] for r in load_codes()),
                              code_texts(load_codes(), self.candidate_template)))
        unknown = [k for k in ret_config if not k.startswith("ret_")]
        if unknown:
            raise TypeError(f"unknown config keys for b5_llm_select: {unknown}")
        self.ret_config = {k[4:]: v for k, v in ret_config.items()}
        if _retriever is not None:  # tests
            self.retriever = _retriever
        elif self.retriever_name == "b3_hybrid":
            from research.systems.b3_hybrid import HybridSystem
            self.retriever = HybridSystem(k=self.n, **self.ret_config)
        elif self.retriever_name == "b4_rerank":
            from research.systems.b4_rerank import RerankSystem
            self.retriever = RerankSystem(n=self.n, **self.ret_config)
        else:
            raise ValueError("retriever must be b3_hybrid or b4_rerank")

    def config(self) -> dict:
        rc = self.retriever.config() if hasattr(self.retriever, "config") else {}
        return {"system": self.name, "paid": True, "model": self.model, "n": self.n,
                "max_codes": self.max_codes, "temperature": self.temperature, "reasoning": self.reasoning,
                "provider": self.provider, "max_tokens": self.max_tokens, "seed": self.seed,
                "params_not_sent": params_not_sent(self.model, {"temperature": self.temperature,
                                                                "seed": self.seed}),
                "prompt_file": PROMPT_FILE, "prompt_hash": self.prompt_hash,
                "candidate_template": resolve_template(self.candidate_template),
                "retriever": self.retriever_name, "retriever_config": rc,
                "ranked_codes": "model ranking only (no retrieval tail)"}

    def messages(self, query: str, candidates: list[str]) -> list[dict]:
        cand = "\n".join(f"{c}: {self.names.get(c, '')}" for c in candidates)
        system = render(self.system_t, max_codes=self.max_codes)
        user = render(self.user_t, max_codes=self.max_codes, candidates=cand, query=query)
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def predict(self, q: Query) -> Prediction:
        t0 = time.perf_counter()
        extras: dict = {}
        try:
            llm = get_llm()
            with usage(llm) as u:
                candidates = [c for c, _ in self.retriever.retrieve(q.text, self.n)]
                extras["candidates"] = candidates
                res = llm.chat(self.messages(q.text, candidates), model=self.model,
                               temperature=self.temperature, json_schema=SCHEMA, reasoning=self.reasoning,
                               provider=self.provider, max_tokens=self.max_tokens, seed=self.seed)
            ranked, info = parse_selection(res.parsed, res.text, candidates, self.max_codes)
            extras.update(info, model=res.model, provider=res.provider, raw_text=res.text,
                          finish_reason=((getattr(res, "raw", None) or {}).get("_meta") or {}).get("finish_reason"))
            p = Prediction(q.pair_id, self.name, ranked, selected_codes=list(ranked), extras=extras)
            if not ranked:
                p.error = f"no valid code in model output (parse_source={info['parse_source']})"
            fill_usage(p, u)
        except Exception as e:  # noqa: BLE001
            p = Prediction(q.pair_id, self.name, [], error=f"{type(e).__name__}: {e}", extras=extras)
        p.latency_s = time.perf_counter() - t0
        return p
