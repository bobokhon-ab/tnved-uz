"""v2: hierarchical classification by tree navigation (design: research/V2_DESIGN.md).

Steps per query:
1. Query analysis (LLM): product, material, function, state, missing facts, a customs-style
   rewrite and candidate headings from model knowledge.
2. Candidates: hybrid retrieval (b3_hybrid or b4_rerank) for the raw text and the rewrite,
   fused with RRF; code ranks -> heading ranks; LLM headings added as one more list.
3. Expert examples: BM25 neighbours from the correction split only (300 verified pairs).
4. Heading decision (LLM, GRI rules): candidate headings with their explanations, plus the
   section and chapter notes. n_samples samples; scores = mean confidence over samples.
5. Code decision inside each of the top `beam` headings: the LLM sees ALL codes of the heading.
6. Final score = heading share x code confidence. ranked_codes = LLM codes by score, then the
   other codes of the beam headings, then the retrieval order (full ranking before the cut).
   selected_codes = codes with score >= select_tau x top score, at most max_set.

Ablation flags: use_rewrite, use_llm_headings, use_notes, use_explanations, use_examples,
beam, n_samples, select_tau / max_set (fixed-k results come from ranked_codes).
Never reads q.gold.
"""
from __future__ import annotations

import csv
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from research.common import reference as R
from research.common.paths import SPLITS
from research.common.schema import Prediction, Query
from research.systems import register
from research.systems._baseline_utils import (as_bool, as_dict, as_float, as_int, as_opt_str, fill_usage,
                                              get_llm, load_prompt, render, split_prompt, usage)
from research.systems.b3_hybrid import rrf


def _obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


_S = {"type": "string"}
_SCORED = lambda key: {"type": "array", "items": _obj({key: _S, "confidence": {"type": "number"}},  # noqa: E731
                                                      [key, "confidence"])}
ANALYZE_SCHEMA = {"name": "query_analysis", "strict": True, "schema": _obj(
    {"product": _S, "material": _S, "function": _S, "state": _S,
     "missing": {"type": "array", "items": _S}, "customs_text": _S,
     "headings": {"type": "array", "items": _S}},
    ["product", "material", "function", "state", "missing", "customs_text", "headings"])}
HEADING_SCHEMA = {"name": "heading_decision", "strict": True,
                  "schema": _obj({"reasoning": _S, "headings": _SCORED("heading")}, ["reasoning", "headings"])}
CODE_SCHEMA = {"name": "code_decision", "strict": True,
               "schema": _obj({"reasoning": _S, "codes": _SCORED("code")}, ["reasoning", "codes"])}


def _digits(s) -> str:
    return "".join(ch for ch in str(s) if ch.isdigit())


def _clip(text: str, n: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[:n].rstrip() + " [...]"


EXCL_RE = re.compile(r"исключ|не включа|не относ|кроме|за исключением", re.I)


def clip_keep_exclusions(text: str, n: int) -> str:
    """Cut a long note or explanation to about n characters, but keep every paragraph that
    states an exclusion ("исключаются", "не включаются", ...): those rules decide between headings.
    Head of the text first (about 60% of n), then exclusion paragraphs in their original order."""
    text = (text or "").strip()
    if len(text) <= n:
        return text
    paras = [x for x in re.split(r"\n(?=\S)", text) if x.strip()]
    head, used = [], 0
    for x in paras:
        if used + len(x) > 0.6 * n and head:
            break
        head.append(x)
        used += len(x) + 1
    rest = paras[len(head):]
    excl = [x for x in rest if EXCL_RE.search(x)]
    out, budget = list(head), n - used
    for x in excl:
        if len(x) > budget:
            x = x[:max(0, budget)].rstrip() + " [...]"
        out.append(x)
        budget -= len(x) + 1
        if budget <= 0:
            break
    return "\n".join(out) + "\n[...]"


def _conf(v) -> float:
    try:
        return min(1.0, max(0.0, float(v)))
    except (TypeError, ValueError):
        return 0.0


def scored_items(parsed, key: str, allowed) -> list[tuple[str, float]]:
    """[(id, confidence)] from model JSON; ids not in `allowed` are dropped; first one wins."""
    out, seen = [], set()
    items = parsed.get(key + "s") if isinstance(parsed, dict) else None
    for it in items or []:
        k = _digits(it.get(key) if isinstance(it, dict) else it)
        if k in allowed and k not in seen:
            seen.add(k)
            out.append((k, _conf(it.get("confidence", 0.5)) if isinstance(it, dict) else 0.5))
    return out


def aggregate_samples(samples: list[list[tuple[str, float]]]) -> list[tuple[str, float]]:
    """Mean confidence over samples (missing = 0); ties broken by mean rank."""
    n = max(1, len(samples))
    conf, rank = {}, {}
    for s in samples:
        for i, (h, c) in enumerate(s):
            conf[h] = conf.get(h, 0.0) + c / n
            rank[h] = rank.get(h, 0.0) + i / n
    for s in samples:  # absent from a sample = rank after its list
        for h in rank:
            if h not in dict(s):
                rank[h] += len(s) / n
    return sorted(conf.items(), key=lambda x: (-x[1], rank[x[0]]))


def heading_order(code_lists: list[list[str]]) -> list[list[str]]:
    """Each ranked code list -> ranked list of its headings (first appearance)."""
    out = []
    for codes in code_lists:
        seen, hs = set(), []
        for c in codes:
            if c[:4] not in seen:
                seen.add(c[:4])
                hs.append(c[:4])
        out.append(hs)
    return out


def final_ranking(beam_heads: list[tuple[str, float]], beam_codes: dict[str, list[tuple[str, float]]],
                  retrieval: list[str]) -> tuple[list[str], dict[str, float]]:
    total = sum(s for _, s in beam_heads) or 1.0
    score = {}
    for h, s in beam_heads:
        for c, cc in beam_codes.get(h, []):
            score[c] = max(score.get(c, 0.0), (s / total) * cc)
    ranked = sorted(score, key=lambda c: -score[c])
    seen = set(ranked)
    for h, _ in beam_heads:  # rest of the beam headings, in retrieval order first
        rest = [c for c in retrieval if c[:4] == h] + R.codes_in(h)
        for c in rest:
            if c not in seen:
                seen.add(c)
                ranked.append(c)
    ranked += [c for c in retrieval if c not in seen]
    return ranked, score


def select_set(ranked: list[str], score: dict[str, float], tau: float, max_set: int) -> list[str]:
    top = score.get(ranked[0], 0.0) if ranked else 0.0
    if top <= 0:
        return ranked[:1]
    return [c for c in ranked if score.get(c, 0.0) >= tau * top][:max_set]


class ExampleIndex:
    """BM25 over the correction split (the only data allowed as expert examples)."""

    def __init__(self, split: str = "correction"):
        from rank_bm25 import BM25Okapi

        from research.common.text import lemma, tokenize
        with (SPLITS / f"{split}.csv").open(encoding="utf-8", newline="") as f:
            self.rows = [(r["text"], r["code"]) for r in csv.DictReader(f)]
        self._tok = lambda t: [lemma(w) for w in tokenize(t)]
        self.bm25 = BM25Okapi([self._tok(t) for t, _ in self.rows])

    def search(self, text: str, k: int) -> list[tuple[str, str, float]]:
        s = self.bm25.get_scores(self._tok(text))
        idx = sorted(range(len(s)), key=lambda i: -s[i])[:k]
        return [(self.rows[i][0], self.rows[i][1], float(s[i])) for i in idx if s[i] > 0]


@lru_cache(maxsize=4)
def _example_index(split: str) -> ExampleIndex:
    return ExampleIndex(split)


@register("v2")
class V2System:
    name = "v2"
    paid = True

    def __init__(self, model="openai/gpt-4o", analysis_model=None, code_model=None, temperature=0,
                 reasoning=None, provider=None, seed=42, max_tokens=None,
                 retriever="b3_hybrid", n_codes=100, n_headings=15, n_llm_headings=5, beam=3,
                 n_samples=1, sample_temperature=0.7, max_headings=5, max_codes=5,
                 use_rewrite=True, use_llm_headings=True, use_notes=True, use_explanations=True,
                 use_examples=True, n_examples=5, example_split="correction",
                 expl_chars=1_000_000, notes_chars=1_000_000,  # full texts (owner decision Dec 24); lower only for an ablation
                  select_tau=0.5, max_set=5, workers=4, leak_experiment=False,
                 _retriever=None, _examples=None, **ret_config):
        # model defaults are placeholders (v1 model); choose real models on dev with --config.
        self.model = str(model)
        self.analysis_model = as_opt_str(analysis_model) or self.model
        self.code_model = as_opt_str(code_model) or self.model
        self.temperature = None if as_opt_str(temperature) is None else float(temperature)
        self.reasoning = as_dict(reasoning) if str(reasoning).strip().startswith("{") else as_opt_str(reasoning)
        self.provider = as_dict(provider) if str(provider).strip().startswith("{") else as_opt_str(provider)
        self.seed = as_int(seed)
        self.max_tokens = as_int(max_tokens) if as_opt_str(max_tokens) else None
        self.retriever_name = str(retriever)
        self.n_codes, self.n_headings = as_int(n_codes), as_int(n_headings)
        self.n_llm_headings, self.beam = as_int(n_llm_headings), as_int(beam)
        self.n_samples, self.sample_temperature = as_int(n_samples), as_float(sample_temperature)
        self.max_headings, self.max_codes = as_int(max_headings), as_int(max_codes)
        self.use_rewrite, self.use_llm_headings = as_bool(use_rewrite), as_bool(use_llm_headings)
        self.use_notes, self.use_explanations = as_bool(use_notes), as_bool(use_explanations)
        self.use_examples, self.n_examples = as_bool(use_examples), as_int(n_examples)
        self.example_split = str(example_split)
        # leak_experiment: the "repeated goods" analysis only. The rewrites of test items (rw_llm) become
        # the example index, on purpose; such a run is never a main result. dev and test stay refused.
        self.leak_experiment = as_bool(leak_experiment)
        allowed = {"correction"} | ({"rw_llm", "rw_raw"} if self.leak_experiment else set())
        if self.use_examples and self.example_split not in allowed:
            raise ValueError("expert examples may come only from the correction split "
                             "(rw_llm/rw_raw only with leak_experiment=true)")
        self.expl_chars, self.notes_chars = as_int(expl_chars), as_int(notes_chars)
        self.select_tau, self.max_set, self.workers = as_float(select_tau), as_int(max_set), as_int(workers)
        self.prompts = {k: load_prompt(f"v2_{k}_ru.txt") for k in ("analyze", "heading", "code")}
        self.templates = {k: split_prompt(t) for k, (t, _) in self.prompts.items()}
        unknown = [k for k in ret_config if not k.startswith("ret_")]
        if unknown:
            raise TypeError(f"unknown config keys for v2: {unknown}")
        self.ret_config = {k[4:]: v for k, v in ret_config.items()}
        if _retriever is not None:
            self.retriever = _retriever
        elif self.retriever_name == "b3_hybrid":
            from research.systems.b3_hybrid import HybridSystem
            self.retriever = HybridSystem(k=self.n_codes, **self.ret_config)
        elif self.retriever_name == "b4_rerank":
            from research.systems.b4_rerank import RerankSystem
            self.retriever = RerankSystem(n=self.n_codes, **self.ret_config)
        else:
            raise ValueError("retriever must be b3_hybrid or b4_rerank")
        self._examples = _examples
        self.valid_headings = frozenset(R.headings())

    # ------------------------------------------------------------------ config
    def config(self) -> dict:
        rc = self.retriever.config() if hasattr(self.retriever, "config") else {}
        keys = ("model", "analysis_model", "code_model", "temperature", "reasoning", "provider", "seed",
                "max_tokens", "n_codes", "n_headings", "n_llm_headings", "beam", "n_samples",
                "sample_temperature", "max_headings", "max_codes", "use_rewrite", "use_llm_headings",
                "use_notes", "use_explanations", "use_examples", "n_examples", "example_split",
                "expl_chars", "notes_chars", "select_tau", "max_set", "leak_experiment")
        return {"system": self.name, "paid": True, **{k: getattr(self, k) for k in keys},
                "prompt_hashes": {k: h for k, (_, h) in self.prompts.items()},
                "retriever": self.retriever_name, "retriever_config": rc,
                "ranked_codes": "LLM codes by score, then rest of beam headings, then retrieval order"}

    # ------------------------------------------------------------------ helpers
    def _chat(self, kind: str, model: str, schema: dict, temperature=None, seed=None, **values):
        system_t, user_t = self.templates[kind]
        msgs = [{"role": "system", "content": render(system_t, **values)},
                {"role": "user", "content": render(user_t, **values)}]
        return get_llm().chat(msgs, model=model, json_schema=schema,
                              temperature=self.temperature if temperature is None else temperature,
                              reasoning=self.reasoning, provider=self.provider, max_tokens=self.max_tokens,
                              seed=self.seed if seed is None else seed)

    def _examples_block(self, text: str) -> tuple[str, list]:
        if not self.use_examples or self.n_examples <= 0:
            return "", []
        idx = self._examples or _example_index(self.example_split)
        hits = idx.search(text, self.n_examples)
        if not hits:
            return "", []
        lines = [f"- \"{_clip(t, 300)}\" -> {c} ({_clip(R.name(c) or '', 120)})" for t, c, _ in hits]
        block = ("\nПохожие товары, классифицированные экспертами (только пример, не готовый ответ):\n"
                 + "\n".join(lines) + "\n")
        return block, [(c, round(s, 3)) for _, c, s in hits]

    def _notes_block(self, heads: list[str]) -> str:
        if not self.use_notes:
            return "(не используются)"
        parts, seen = [], set()
        for h in heads:
            sec, ch = R.section(h), h[:2]
            for level, key, title in (("section", sec, f"Раздел {sec}"), ("chapter", ch, f"Группа {ch}")):
                if key and (level, key) not in seen:
                    seen.add((level, key))
                    t = R.notes(level, key)
                    if t:
                        parts.append(f"[{title}]\n{clip_keep_exclusions(t, self.notes_chars)}")
        return "\n\n".join(parts) or "(нет примечаний)"

    def _candidates_block(self, heads: list[str]) -> str:
        out = []
        for h in heads:
            line = f"{h} — {R.heading_name(h) or ''} (группа {h[:2]}: {R.chapter_name(h) or ''})"
            if self.use_explanations:
                e = R.heading_explanation(h)
                if e:
                    line += f"\nПояснение: {clip_keep_exclusions(e, self.expl_chars)}"
            out.append(line)
        return "\n\n".join(out)

    @staticmethod
    def _analysis_text(a: dict | None) -> str:
        if not a:
            return "(нет)"
        miss = ", ".join(a.get("missing") or []) or "—"
        return (f"товар: {a.get('product', '')}; материал: {a.get('material', '')}; "
                f"назначение: {a.get('function', '')}; состояние: {a.get('state', '')}; "
                f"не хватает: {miss}")

    def _code_lines(self, h: str) -> str:
        hn = R.heading_name(h) or ""
        lines = []
        for c in R.codes_in(h):
            fn = R.full_name(c) or ""
            short = fn[len(hn):].lstrip(" :") if hn and fn.startswith(hn.rstrip(":")) else fn
            lines.append(f"{c}: {short or R.name(c) or ''}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ steps
    def _decide_codes(self, q_text: str, analysis_txt: str, examples: str, h: str):
        allowed = set(R.codes_in(h))
        res = self._chat("code", self.code_model, CODE_SCHEMA, query=q_text, analysis=analysis_txt,
                         examples=examples, chapter=h[:2], heading=h, heading_name=R.heading_name(h) or "",
                         notes=clip_keep_exclusions(R.notes("chapter", h[:2]), self.notes_chars) if self.use_notes else "(не используются)",
                         codes=self._code_lines(h), max_codes=self.max_codes)
        items = scored_items(res.parsed, "code", allowed)
        if len(allowed) == 1 and not items:
            items = [(next(iter(allowed)), 1.0)]
        return items, {"heading": h, "codes": items, "reasoning": (res.parsed or {}).get("reasoning"),
                       "parsed": res.parsed is not None}

    def predict(self, q: Query) -> Prediction:
        t0 = time.perf_counter()
        ex: dict = {"timings": {}}
        tm = ex["timings"]
        try:
            llm = get_llm()
            with usage(llm) as u:
                # 1. analysis
                analysis = None
                if self.use_rewrite or self.use_llm_headings:
                    t = time.perf_counter()
                    r = self._chat("analyze", self.analysis_model, ANALYZE_SCHEMA, query=q.text,
                                   n_llm_headings=self.n_llm_headings)
                    analysis = r.parsed if isinstance(r.parsed, dict) else None
                    tm["analyze"] = time.perf_counter() - t
                ex["analysis"] = analysis
                a_txt = self._analysis_text(analysis)
                # 2. candidates
                t = time.perf_counter()
                views = [q.text]
                if self.use_rewrite and analysis and analysis.get("customs_text"):
                    views.append(str(analysis["customs_text"]))
                code_lists = [[c for c, _ in self.retriever.retrieve(v, self.n_codes)] for v in views]
                retrieval = [c for c, _ in rrf(code_lists)] if len(code_lists) > 1 else code_lists[0]
                head_lists = heading_order(code_lists)
                llm_heads = []
                if self.use_llm_headings and analysis:
                    llm_heads = [h for h in (_digits(x)[:4] for x in analysis.get("headings") or [])
                                 if h in self.valid_headings][: self.n_llm_headings]
                    if llm_heads:
                        head_lists.append(llm_heads)
                cand_heads = [h for h, _ in rrf(head_lists)][: self.n_headings]
                tm["retrieve"] = time.perf_counter() - t
                ex.update(views=views, llm_headings=llm_heads, candidate_headings=cand_heads,
                          retrieval_top=retrieval[:20])
                # 3. examples
                examples, ex["examples"] = self._examples_block(q.text)
                # 4. heading decision (samples in parallel)
                t = time.perf_counter()
                allowed = set(cand_heads)
                values = dict(query=q.text, analysis=a_txt, examples=examples,
                              notes=self._notes_block(cand_heads), candidates=self._candidates_block(cand_heads),
                              max_headings=self.max_headings)
                temps = [None] + [self.sample_temperature] * (self.n_samples - 1)
                with ThreadPoolExecutor(max_workers=max(1, min(self.workers, self.n_samples))) as pool:
                    futs = [llm.submit_in_scope(pool, self._chat, "heading", self.model, HEADING_SCHEMA,
                                                temperature=tp, seed=self.seed + i, **values)
                            for i, tp in enumerate(temps)]
                    results = [f.result() for f in futs]
                samples = [scored_items(r.parsed, "heading", allowed) for r in results]
                heads = aggregate_samples([s for s in samples if s])
                ex["heading_samples"] = samples
                ex["heading_reasoning"] = (results[0].parsed or {}).get("reasoning")
                if not heads:  # fall back to the retrieval order; recorded
                    ex["fallback_heading"] = True
                    heads = [(h, 1.0 / (i + 1)) for i, h in enumerate(cand_heads)]
                ex["agreement"] = (sum(1 for s in samples if s and s[0][0] == heads[0][0]) / len(samples)
                                   if samples else 0.0)
                tm["heading"] = time.perf_counter() - t
                # 5. code decision in each beam heading (parallel)
                t = time.perf_counter()
                beam_heads = [(h, max(s, 1e-6)) for h, s in heads[: self.beam]]
                with ThreadPoolExecutor(max_workers=max(1, min(self.workers, len(beam_heads)))) as pool:
                    futs = {h: llm.submit_in_scope(pool, self._decide_codes, q.text, a_txt, examples, h)
                            for h, _ in beam_heads}
                    beams = {h: f.result() for h, f in futs.items()}
                tm["codes"] = time.perf_counter() - t
                beam_codes = {h: items for h, (items, _) in beams.items()}
                ex["beams"] = [info for _, info in beams.values()]
                ex["heading_scores"] = [(h, round(s, 4)) for h, s in heads[:10]]
            # 6. final ranking and set
            ranked, score = final_ranking(beam_heads, beam_codes, retrieval)
            selected = select_set(ranked, score, self.select_tau, self.max_set)
            ex["code_scores"] = {c: round(s, 4) for c, s in sorted(score.items(), key=lambda x: -x[1])[:10]}
            p = Prediction(q.pair_id, self.name, ranked, selected_codes=selected, extras=ex)
            if not score:
                p.error = "no code chosen by the LLM in any beam heading"
            fill_usage(p, u)
        except Exception as e:  # noqa: BLE001
            p = Prediction(q.pair_id, self.name, [], error=f"{type(e).__name__}: {e}", extras=ex)
        p.latency_s = time.perf_counter() - t0
        return p
