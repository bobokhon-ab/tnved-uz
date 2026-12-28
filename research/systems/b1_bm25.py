"""B1: BM25 (rank_bm25 Okapi) over the code texts of the 2022 list.

Output: ranked_codes = top `k` codes (default 50, also the candidate list for B5);
selected_codes = top `select_k` (default 10). A retriever has no dynamic-k, so HitRate
of B1-B4 equals Hit@select_k.
"""
from __future__ import annotations

import time

import numpy as np

from research.common import text as T
from research.common.dense_index import DEFAULT_TEMPLATE, code_texts, load_codes, resolve_template
from research.common.schema import Prediction, Query
from research.systems import register
from research.systems._baseline_utils import as_bool, as_float, as_int


class BM25Index:
    def __init__(self, rows=None, template=DEFAULT_TEMPLATE, norm="lemma", stopwords=True,
                 drop_numbers=True, k1=1.5, b=0.75):
        from rank_bm25 import BM25Okapi

        self.rows = tuple(rows) if rows is not None else load_codes()
        self.codes = [r["code"] for r in self.rows]
        self.opts = dict(norm=norm, stopwords=stopwords, drop_numbers=drop_numbers)
        docs = [T.analyze(t, **self.opts) for t in code_texts(self.rows, template)]
        self.bm25 = BM25Okapi(docs, k1=k1, b=b)

    def query_tokens(self, text: str) -> list[str]:
        return T.analyze(text, **self.opts)

    def search(self, text: str, k: int = 50) -> list[tuple[str, float]]:
        toks = self.query_tokens(text)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        k = min(int(k), len(scores))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        return [(self.codes[i], float(scores[i])) for i in idx if scores[i] > 0]


@register("b1_bm25")
class BM25System:
    name = "b1_bm25"

    def __init__(self, k=50, select_k=10, norm="lemma", template=DEFAULT_TEMPLATE, k1=1.5, b=0.75,
                 stopwords=True, drop_numbers=True, rows=None):
        self.k, self.select_k = as_int(k), as_int(select_k)
        self.norm, self.template = str(norm), str(template)
        self.k1, self.b = as_float(k1), as_float(b)
        self.stopwords, self.drop_numbers = as_bool(stopwords), as_bool(drop_numbers)
        self.index = BM25Index(rows, self.template, self.norm, self.stopwords, self.drop_numbers,
                               self.k1, self.b)

    def config(self) -> dict:
        return {
            "system": self.name, "paid": False, "k": self.k, "select_k": self.select_k,
            "norm": self.norm, "template": resolve_template(self.template), "k1": self.k1, "b": self.b,
            "stopwords": self.stopwords, "drop_numbers": self.drop_numbers,
            "tokenizer": "research.common.text.analyze", "bm25": "rank_bm25.BM25Okapi",
        }

    def retrieve(self, text: str, k: int | None = None) -> list[tuple[str, float]]:
        return self.index.search(text, k or self.k)

    def predict(self, q: Query) -> Prediction:
        t0 = time.perf_counter()
        try:
            hits = self.retrieve(q.text, self.k)
            ranked = [c for c, _ in hits]
            return Prediction(q.pair_id, self.name, ranked, selected_codes=ranked[: self.select_k],
                              latency_s=time.perf_counter() - t0,
                              extras={"scores": [round(s, 4) for _, s in hits[:10]]})
        except Exception as e:  # noqa: BLE001 - contract: never raise out of predict
            return Prediction(q.pair_id, self.name, [], latency_s=time.perf_counter() - t0,
                              error=f"{type(e).__name__}: {e}")
