"""B4: B3 hybrid top-N (default 50), then a cross-encoder reranker.

reranker_backend:
- "local" (default, free): sentence-transformers CrossEncoder on this machine.
  BAAI/bge-reranker-v2-m3 (default) or Qwen/Qwen3-Reranker-0.6B / -4B / -8B
  (the Qwen repos ship a sentence-transformers config, so CrossEncoder loads them).
- "api" (paid): OpenRouter POST /api/v1/rerank (checked Dec 23, 2026, 14 models at
  /api/v1/rerank/models, e.g. cohere/rerank-v3.5, cohere/rerank-4-pro, qwen/qwen3-reranker-8b).
  research.common.llm has no rerank call in the contract; B4 uses llm.rerank if it exists,
  else a direct HTTPS call with OPENROUTER_API_KEY from os.environ. Cost comes from usage.cost.

Output: ranked_codes = all N reranked codes; selected_codes = top select_k (10).
"""
from __future__ import annotations

import os
import time

from research.common.dense_index import DEFAULT_TEMPLATE, code_texts, load_codes, pick_device, resolve_template
from research.common.schema import Prediction, Query
from research.systems import register
from research.systems._baseline_utils import as_int, fill_usage, get_llm, usage
from research.systems.b3_hybrid import HybridSystem

OPENROUTER_RERANK_URL = "https://openrouter.ai/api/v1/rerank"


class LocalReranker:
    def __init__(self, model: str, device="auto", max_length=512, batch_size=16):
        from sentence_transformers import CrossEncoder

        self.device = pick_device(device)
        self.model = CrossEncoder(model, device=self.device, max_length=int(max_length))
        self.batch_size = int(batch_size)

    def scores(self, query: str, docs: list[str]) -> tuple[list[float], dict]:
        s = self.model.predict([(query, d) for d in docs], batch_size=self.batch_size,
                               show_progress_bar=False, convert_to_numpy=True)
        return [float(x) for x in s], {}


class ApiReranker:
    def __init__(self, model: str, timeout=60):
        self.model, self.timeout = model, int(timeout)

    def scores(self, query: str, docs: list[str]) -> tuple[list[float], dict]:
        try:
            llm = get_llm()
        except ImportError:
            llm = None
        if llm is not None and hasattr(llm, "rerank"):
            via = "llm.rerank"
            res = llm.rerank(query=query, documents=docs, model=self.model)
            data = res if isinstance(res, dict) else getattr(res, "raw", {}) or {}
        else:
            import requests

            via = "http"
            key = os.environ.get("OPENROUTER_API_KEY")
            if not key:
                raise RuntimeError("OPENROUTER_API_KEY is not set (API reranker is paid)")
            r = requests.post(OPENROUTER_RERANK_URL, timeout=self.timeout,
                              headers={"Authorization": f"Bearer {key}"},
                              json={"model": self.model, "query": query, "documents": docs})
            r.raise_for_status()
            data = r.json()
        out = [float("-inf")] * len(docs)
        for item in data.get("results", []):
            out[int(item["index"])] = float(item["relevance_score"])
        u = data.get("usage") or {}
        return out, {"rerank_via": via, "rerank_cost_usd": float(u.get("cost") or 0.0), "rerank_tokens": int(u.get("total_tokens") or 0),
                     "provider": data.get("provider")}


@register("b4_rerank")
class RerankSystem:
    name = "b4_rerank"

    def __init__(self, n=50, select_k=10, reranker="BAAI/bge-reranker-v2-m3", reranker_backend="local",
                 reranker_device="auto", reranker_max_length=512, reranker_batch_size=16,
                 doc_template=DEFAULT_TEMPLATE, **hybrid_config):
        self.n, self.select_k = as_int(n), as_int(select_k)
        self.reranker_name, self.reranker_backend = str(reranker), str(reranker_backend)
        self.doc_template = str(doc_template)
        self.reranker_max_length = as_int(reranker_max_length)
        self.hybrid = HybridSystem(k=self.n, **hybrid_config)
        self.doc_text = dict(zip((r["code"] for r in load_codes()), code_texts(load_codes(), self.doc_template)))
        if self.reranker_backend == "local":
            self.reranker = LocalReranker(self.reranker_name, reranker_device, self.reranker_max_length,
                                          as_int(reranker_batch_size))
        elif self.reranker_backend == "api":
            self.reranker = ApiReranker(self.reranker_name)
        else:
            raise ValueError("reranker_backend must be local or api")
        self.paid = self.hybrid.paid or self.reranker_backend == "api"


    def config(self) -> dict:
        h = self.hybrid.config()
        for key in ("system", "paid", "select_k"):
            h.pop(key, None)
        return {"system": self.name, "paid": self.paid, "n": self.n, "select_k": self.select_k,
                "reranker": self.reranker_name, "reranker_backend": self.reranker_backend,
                "reranker_device": getattr(self.reranker, "device", None),
                "reranker_max_length": self.reranker_max_length,
                "doc_template": resolve_template(self.doc_template), "hybrid": h}

    def retrieve(self, text: str, k: int | None = None) -> list[tuple[str, float]]:
        hits, _ = self._rerank(text)
        return hits[: (k or self.n)]

    def _rerank(self, text: str):
        cands = [c for c, _ in self.hybrid.retrieve(text, self.n)]
        if not cands:
            return [], {}
        scores, info = self.reranker.scores(text, [self.doc_text[c] for c in cands])
        order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))  # ties keep hybrid order
        return [(cands[i], scores[i]) for i in order], info

    def predict(self, q: Query) -> Prediction:
        t0 = time.perf_counter()
        try:
            with usage(get_llm() if self.paid else None) as u:
                hits, info = self._rerank(q.text)
            ranked = [c for c, _ in hits]
            p = Prediction(q.pair_id, self.name, ranked, selected_codes=ranked[: self.select_k],
                           extras={"scores": [round(s, 4) for _, s in hits[:10]], **info})
            fill_usage(p, u)
            if info.get("rerank_via") == "http":  # not seen by llm.usage_scope
                p.cost_usd += info["rerank_cost_usd"]
        except Exception as e:  # noqa: BLE001
            p = Prediction(q.pair_id, self.name, [], error=f"{type(e).__name__}: {e}")
        p.latency_s = time.perf_counter() - t0
        return p

