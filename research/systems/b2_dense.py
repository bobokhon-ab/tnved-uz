"""B2: dense retrieval only.

Default: openai/text-embedding-3-large through research.common.llm.embed (paid, the v1 model).
Note: v1 called the OpenAI API with a `dimensions` setting from .env; llm.embed has no such
option, so B2 uses the model's full vector size.
backend=local: sentence-transformers on this machine (free), e.g. model=BAAI/bge-m3.

Output as in B1: ranked_codes = top k (50), selected_codes = top select_k (10).
"""
from __future__ import annotations

import time

from research.common.dense_index import DEFAULT_TEMPLATE, DenseIndex
from research.common.schema import Prediction, Query
from research.systems import register
from research.systems._baseline_utils import as_int, as_opt_str, fill_usage, get_llm, usage


def make_dense(model, backend, template, device="auto", max_seq_length=512, batch_size=32,
               query_prefix=None, passage_prefix=None) -> DenseIndex:
    return DenseIndex(model=model, backend=backend, template=template, device=device,
                      max_seq_length=as_int(max_seq_length) if max_seq_length else None,
                      batch_size=as_int(batch_size), query_prefix=as_opt_str(query_prefix),
                      passage_prefix=as_opt_str(passage_prefix))


@register("b2_dense")
class DenseSystem:
    name = "b2_dense"

    def __init__(self, model="openai/text-embedding-3-large", backend="api", k=50, select_k=10,
                 template=DEFAULT_TEMPLATE, device="auto", max_seq_length=512, batch_size=32,
                 query_prefix=None, passage_prefix=None):
        self.k, self.select_k = as_int(k), as_int(select_k)
        self.backend = str(backend)
        self.paid = self.backend == "api"  # instance attribute: the runner reads config()["paid"]
        self.index = make_dense(str(model), self.backend, str(template), device, max_seq_length,
                                batch_size, query_prefix, passage_prefix)


    def config(self) -> dict:
        return {"system": self.name, "paid": self.paid, "k": self.k, "select_k": self.select_k,
                "dense": self.index.config()}

    def retrieve(self, text: str, k: int | None = None) -> list[tuple[str, float]]:
        return self.index.search(text, k or self.k)

    def predict(self, q: Query) -> Prediction:
        t0 = time.perf_counter()
        try:
            with usage(get_llm() if self.paid else None) as u:
                hits = self.retrieve(q.text, self.k)
            ranked = [c for c, _ in hits]
            p = Prediction(q.pair_id, self.name, ranked, selected_codes=ranked[: self.select_k],
                           extras={"scores": [round(s, 4) for _, s in hits[:10]]})
            fill_usage(p, u)
        except Exception as e:  # noqa: BLE001
            p = Prediction(q.pair_id, self.name, [], error=f"{type(e).__name__}: {e}")
        p.latency_s = time.perf_counter() - t0
        return p
