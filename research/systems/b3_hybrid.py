"""B3: BM25 + dense retrieval fused with Reciprocal Rank Fusion (RRF).

RRF score of a code = sum over lists of weight / (rrf_k + rank), rank 1-based (Cormack et al., 2009).
Each list is cut at `depth` (default 100) before fusion.
Default dense part = B2 default (API, paid). dense_backend=local + dense_model=BAAI/bge-m3 is free.
"""
from __future__ import annotations

import time

from research.common.dense_index import DEFAULT_TEMPLATE
from research.common.schema import Prediction, Query
from research.systems import register
from research.systems._baseline_utils import as_bool, as_float, as_int, fill_usage, get_llm, usage
from research.systems.b1_bm25 import BM25System
from research.systems.b2_dense import DenseSystem


def rrf(lists, k: float = 60, weights=None) -> list[tuple[str, float]]:
    """Fuse ranked lists of codes. Ties: better best-rank first, then code string."""
    weights = list(weights) if weights is not None else [1.0] * len(lists)
    score: dict[str, float] = {}
    best: dict[str, int] = {}
    for lst, w in zip(lists, weights):
        for r, code in enumerate(lst, start=1):
            score[code] = score.get(code, 0.0) + w / (k + r)
            best[code] = min(best.get(code, r), r)
    return sorted(score.items(), key=lambda x: (-x[1], best[x[0]], x[0]))


@register("b3_hybrid")
class HybridSystem:
    name = "b3_hybrid"

    def __init__(self, k=50, select_k=10, rrf_k=60, depth=100, bm25_weight=1.0, dense_weight=1.0,
                 bm25_norm="lemma", bm25_template=DEFAULT_TEMPLATE, bm25_stopwords=True,
                 bm25_drop_numbers=True,
                 dense_model="openai/text-embedding-3-large", dense_backend="api",
                 dense_template=DEFAULT_TEMPLATE, dense_device="auto", dense_max_seq_length=512):
        self.k, self.select_k, self.depth = as_int(k), as_int(select_k), as_int(depth)
        self.rrf_k = as_float(rrf_k)
        self.weights = (as_float(bm25_weight), as_float(dense_weight))
        self.bm25 = BM25System(k=self.depth, norm=bm25_norm, template=bm25_template,
                               stopwords=as_bool(bm25_stopwords), drop_numbers=as_bool(bm25_drop_numbers))
        self.dense = DenseSystem(model=dense_model, backend=dense_backend, k=self.depth,
                                 template=dense_template, device=dense_device,
                                 max_seq_length=dense_max_seq_length)
        self.paid = self.dense.paid


    def config(self) -> dict:
        b, d = self.bm25.config(), self.dense.config()
        for c in (b, d):
            for key in ("system", "k", "select_k", "paid"):
                c.pop(key, None)
        return {"system": self.name, "paid": self.paid, "k": self.k, "select_k": self.select_k,
                "fusion": "rrf", "rrf_k": self.rrf_k, "depth": self.depth,
                "weights": {"bm25": self.weights[0], "dense": self.weights[1]},
                "bm25": b, "dense": d["dense"]}

    def retrieve(self, text: str, k: int | None = None) -> list[tuple[str, float]]:
        lists = [[c for c, _ in self.bm25.retrieve(text, self.depth)],
                 [c for c, _ in self.dense.retrieve(text, self.depth)]]
        return rrf(lists, self.rrf_k, self.weights)[: (k or self.k)]

    def predict(self, q: Query) -> Prediction:
        t0 = time.perf_counter()
        try:
            with usage(get_llm() if self.paid else None) as u:
                hits = self.retrieve(q.text, self.k)
            ranked = [c for c, _ in hits]
            p = Prediction(q.pair_id, self.name, ranked, selected_codes=ranked[: self.select_k],
                           extras={"scores": [round(s, 5) for _, s in hits[:10]]})
            fill_usage(p, u)
        except Exception as e:  # noqa: BLE001
            p = Prediction(q.pair_id, self.name, [], error=f"{type(e).__name__}: {e}")
        p.latency_s = time.perf_counter() - t0
        return p
