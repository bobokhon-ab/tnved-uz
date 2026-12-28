"""Embedding index over the 12,813 codes of the 2022 list.

Backends:
- "local": sentence-transformers on this machine (device "mps" on Apple silicon, else "cpu").
- "api":   research.common.llm.embed (OpenRouter embedding models; paid).

The code matrix is cached at processed/indexes/emb_<safe_model>_<texthash>.npy.
<texthash> covers the codes, the code texts (after the template) and the passage prefix,
so a template change makes a new cache file.

Search is cosine top-k with numpy (rows are L2-normalized).

The "api" backend builds (or loads) the matrix lazily, at the first search: so config() and the
runner's --yes-spend guard run before any paid call. The build runs in an empty context, so its
cost is not added to the usage scope of the query that triggered it; it is in build_info and in
the .json file next to the cache.
"""
from __future__ import annotations

import contextvars
import csv
import hashlib
import json
import re
import threading
import time
from functools import lru_cache

import numpy as np

from research.common.paths import INDEXES, REFERENCE

# Code text templates: str.format over one codes.csv row.
TEMPLATES = {
    "full_name": "{full_name}",
    "name": "{name}",
    "heading_full": "{heading_name} {full_name}",
    "chapter_full": "{chapter_name}: {full_name}",
}
DEFAULT_TEMPLATE = "full_name"

# Known query / passage prefixes for local models. A config value overrides them.
_PREFIXES = {
    "intfloat/multilingual-e5": ("query: ", "passage: "),
    "qwen/qwen3-embedding": (
        "Instruct: Given a goods description from a customs declaration, "
        "retrieve the matching customs tariff (TN VED) code description\nQuery: ",
        "",
    ),
}


@lru_cache(maxsize=1)
def load_codes() -> tuple[dict, ...]:
    """Rows of processed/reference/codes.csv in file order (codes stay strings)."""
    with (REFERENCE / "codes.csv").open(encoding="utf-8", newline="") as f:
        return tuple(csv.DictReader(f))


def resolve_template(template: str) -> str:
    """A template name from TEMPLATES or a raw format string."""
    return TEMPLATES.get(template, template)


def code_texts(rows, template: str = DEFAULT_TEMPLATE) -> list[str]:
    fmt = resolve_template(template)
    return [re.sub(r"\s+", " ", fmt.format(**r)).strip() for r in rows]


def default_prefixes(model: str) -> tuple[str, str]:
    m = model.lower()
    for key, val in _PREFIXES.items():
        if m.startswith(key):
            return val
    return "", ""


def pick_device(device: str | None = None) -> str:
    if device and device != "auto":
        return device
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def _llm():
    import importlib

    return importlib.import_module("research.common.llm")


class DenseIndex:
    """Embedding matrix of all code texts plus cosine search."""

    def __init__(
        self,
        model: str = "BAAI/bge-m3",
        backend: str = "local",
        template: str = DEFAULT_TEMPLATE,
        device: str | None = "auto",
        batch_size: int = 32,
        query_prefix: str | None = None,
        passage_prefix: str | None = None,
        max_seq_length: int | None = 512,
        api_batch: int = 256,
        rows=None,
    ):
        if backend not in ("local", "api"):
            raise ValueError(f"backend must be local or api, not {backend!r}")
        self.model_name = model
        self.backend = backend
        self.template = template
        self.batch_size = int(batch_size)
        self.api_batch = int(api_batch)
        self.max_seq_length = int(max_seq_length) if max_seq_length else None
        dq, dp = default_prefixes(model) if backend == "local" else ("", "")
        self.query_prefix = dq if query_prefix is None else query_prefix
        self.passage_prefix = dp if passage_prefix is None else passage_prefix
        self.device = pick_device(device) if backend == "local" else None
        self.rows = tuple(rows) if rows is not None else load_codes()
        self.codes = [r["code"] for r in self.rows]
        self.texts = code_texts(self.rows, template)
        self._st = None
        self.build_info: dict = {}
        self._lock = threading.Lock()
        self._matrix = self._load_or_build() if backend == "local" else None

    @property
    def matrix(self) -> np.ndarray:
        if self._matrix is None:
            with self._lock:
                if self._matrix is None:
                    self._matrix = contextvars.Context().run(self._load_or_build)
        return self._matrix

    # ---------- settings ----------
    def config(self) -> dict:
        return {
            "model": self.model_name,
            "backend": self.backend,
            "template": resolve_template(self.template),
            "device": self.device,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
            "max_seq_length": self.max_seq_length if self.backend == "local" else None,
            "text_hash": self.text_hash,
            "n_codes": len(self.codes),
        }

    @property
    def text_hash(self) -> str:
        h = hashlib.sha256()
        h.update(self.passage_prefix.encode("utf-8"))
        for c, t in zip(self.codes, self.texts):
            h.update(f"{c}\t{t}\n".encode("utf-8"))
        return h.hexdigest()[:12]

    @property
    def cache_path(self):
        return INDEXES / f"emb_{_safe(self.model_name)}_{self.text_hash}.npy"

    # ---------- encoding ----------
    def _model(self):
        if self._st is None:
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(self.model_name, device=self.device)
            if self.max_seq_length:
                self._st.max_seq_length = self.max_seq_length
        return self._st

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        texts = [prefix + t for t in texts]
        if self.backend == "local":
            vecs = self._model().encode(
                texts, batch_size=self.batch_size, convert_to_numpy=True,
                normalize_embeddings=True, show_progress_bar=len(texts) > 1000,
            )
            return np.asarray(vecs, dtype=np.float32)
        llm = _llm()
        out = []
        for i in range(0, len(texts), self.api_batch):
            res = llm.embed(texts[i : i + self.api_batch], model=self.model_name)
            out.append(np.asarray(res.vectors, dtype=np.float32))
            self.build_info["api_tokens"] = self.build_info.get("api_tokens", 0) + int(res.tokens or 0)
            self.build_info["api_cost_usd"] = self.build_info.get("api_cost_usd", 0.0) + float(res.cost_usd or 0)
        m = np.vstack(out)
        return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)

    def _load_or_build(self) -> np.ndarray:
        path = self.cache_path
        if path.exists():
            m = np.load(path)
            if m.shape[0] == len(self.codes):
                self.build_info["cache"] = "hit"
                return m
        INDEXES.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        m = self._encode(self.texts, self.passage_prefix)
        self.build_info.update(cache="built", build_s=round(time.perf_counter() - t0, 1))
        np.save(path, m)
        meta = dict(self.config(), **self.build_info, shape=list(m.shape))
        path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        return m

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(list(texts), self.query_prefix)

    # ---------- search ----------
    def search_vec(self, qvec: np.ndarray, k: int = 50) -> list[tuple[str, float]]:
        scores = self.matrix @ qvec.astype(np.float32)
        k = min(int(k), len(scores))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        return [(self.codes[i], float(scores[i])) for i in idx]

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        return self.search_vec(self.encode_queries([query])[0], k)
