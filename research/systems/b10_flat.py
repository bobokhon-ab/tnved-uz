"""B10: flat selection with v2's model and rules (control baseline).

Question: does v2's tree navigation (heading decision, then code decision in the beam headings)
help, compared with one flat choice among candidate codes with the same model and the same rules?
Steps 1-2 are v2's own steps (query analysis, hybrid retrieval of raw text + rewrite, LLM headings,
RRF -> 15 candidate headings), run through a V2System with the same config, so the analysis call
comes from the disk cache when the settings match.
Step 3 (flat): ONE call to v2's decision model. It sees the same section/chapter notes and heading
explanations as v2's heading step, and a flat list of `n` candidate codes (full hierarchical names):
codes of the 15 candidate headings in retrieval order, then the remaining codes of those headings
in candidate-heading order, cut at n.
ranked_codes = LLM codes by confidence, then the rest of the pool, then the retrieval order.
selected_codes = v2's set rule (select_tau, max_set) on the LLM confidences.
"""
from __future__ import annotations

import time

from research.common import reference as R
from research.common.schema import Prediction, Query
from research.systems import register
from research.systems._baseline_utils import (as_int, fill_usage, get_llm, load_prompt, render, split_prompt,
                                              usage)
from research.systems.b3_hybrid import rrf
from research.systems.v2 import (ANALYZE_SCHEMA, CODE_SCHEMA, V2System, _digits, heading_order, scored_items,
                                 select_set)

PROMPT_FILE = "b10_flat_ru.txt"


def flat_pool(retrieval: list[str], cand_heads: list[str], n: int) -> list[str]:
    heads = set(cand_heads)
    pool = [c for c in retrieval if c[:4] in heads]
    seen = set(pool)
    for h in cand_heads:
        for c in R.codes_in(h):
            if c not in seen:
                seen.add(c)
                pool.append(c)
    return pool[:n]


@register("b10_flat")
class FlatSystem:
    name = "b10_flat"
    paid = True

    def __init__(self, n=50, _v2=None, **v2_config):
        self.n = as_int(n)
        v2_config.setdefault("use_examples", False)
        self.v2 = _v2 or V2System(**v2_config)
        self.prompt, self.prompt_hash = load_prompt(PROMPT_FILE)
        self.system_t, self.user_t = split_prompt(self.prompt)

    def config(self) -> dict:
        v2c = self.v2.config()
        return {"system": self.name, "paid": True, "n": self.n, "prompt_file": PROMPT_FILE,
                "prompt_hash": self.prompt_hash, "decision_model": self.v2.model,
                "select_tau": self.v2.select_tau, "max_set": self.v2.max_set,
                "v2_steps_1_2_config": v2c,
                "ranked_codes": "LLM codes by confidence, then rest of pool, then retrieval order"}

    def predict(self, q: Query) -> Prediction:
        v2 = self.v2
        t0 = time.perf_counter()
        ex: dict = {}
        try:
            llm = get_llm()
            with usage(llm) as u:
                # steps 1-2: identical to v2.predict
                r = v2._chat("analyze", v2.analysis_model, ANALYZE_SCHEMA, query=q.text,
                             n_llm_headings=v2.n_llm_headings)
                analysis = r.parsed if isinstance(r.parsed, dict) else None
                a_txt = v2._analysis_text(analysis)
                views = [q.text]
                if v2.use_rewrite and analysis and analysis.get("customs_text"):
                    views.append(str(analysis["customs_text"]))
                code_lists = [[c for c, _ in v2.retriever.retrieve(v, v2.n_codes)] for v in views]
                retrieval = [c for c, _ in rrf(code_lists)] if len(code_lists) > 1 else code_lists[0]
                head_lists = heading_order(code_lists)
                if v2.use_llm_headings and analysis:
                    llm_heads = [h for h in (_digits(x)[:4] for x in analysis.get("headings") or [])
                                 if h in v2.valid_headings][: v2.n_llm_headings]
                    if llm_heads:
                        head_lists.append(llm_heads)
                cand_heads = [h for h, _ in rrf(head_lists)][: v2.n_headings]
                pool = flat_pool(retrieval, cand_heads, self.n)
                ex.update(analysis=analysis, candidate_headings=cand_heads, pool=pool)
                # step 3: one flat decision
                lines = "\n".join(f"{c}: {R.full_name(c) or R.name(c) or ''}" for c in pool)
                values = dict(query=q.text, analysis=a_txt, notes=v2._notes_block(cand_heads),
                              headings=v2._candidates_block(cand_heads), codes=lines, max_codes=v2.max_codes)
                msgs = [{"role": "system", "content": render(self.system_t, **values)},
                        {"role": "user", "content": render(self.user_t, **values)}]
                res = llm.chat(msgs, model=v2.model, json_schema=CODE_SCHEMA, temperature=v2.temperature,
                               reasoning=v2.reasoning, provider=v2.provider, max_tokens=v2.max_tokens,
                               seed=v2.seed)
                items = scored_items(res.parsed, "code", set(pool))
                ex.update(codes=items, reasoning=(res.parsed or {}).get("reasoning"),
                          parsed=res.parsed is not None, model=res.model, provider=res.provider)
            score = dict(items)
            ranked = sorted(score, key=lambda c: -score[c])
            seen = set(ranked)
            for c in pool + retrieval:
                if c not in seen:
                    seen.add(c)
                    ranked.append(c)
            selected = select_set(ranked, score, v2.select_tau, v2.max_set)
            p = Prediction(q.pair_id, self.name, ranked, selected_codes=selected, extras=ex)
            if not score:
                p.error = "no code chosen by the LLM"
            fill_usage(p, u)
        except Exception as e:  # noqa: BLE001
            p = Prediction(q.pair_id, self.name, [], error=f"{type(e).__name__}: {e}", extras=ex)
        p.latency_s = time.perf_counter() - t0
        return p
