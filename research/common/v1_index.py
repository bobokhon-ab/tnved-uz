"""v1-style Qdrant index: code texts, payloads, collection names, local client.

Used by scripts/build_index_v1.py (build) and research/systems/v1.py (search).

What v1 did (data_pipeline/data_embedding/tnved_products_embeddings.py):
- read ../data/tnved_data.xlsx (scraped from tarif.customs.uz), columns
  "ТН ВЭД", "Наименование продукции", "Ед. изм.", "Доп. ед. изм.";
- embedded the column "Наименование продукции (cleaned)", made by
  data_pipeline/data_processing/analysis.ipynb: lower case, ":" -> " > ", collapse spaces;
- payload {"ТН ВЭД", "Наименование продукции" (raw name), "Ед. изм.", "prefixes"};
- prefixes = [c[:2], c[:4], c[:6], c[:9], c]; point id = row number; cosine; 3072 dims.

Our source is processed/reference/codes.csv (official 2022 list, 12,813 codes).
The site name of a code is the full hierarchical name joined with ":" (seen in v1 bot answers).
Our `full_name` is the same hierarchy joined with " : ". After v1's cleaning both give the same text.
"""
from __future__ import annotations

import csv
import hashlib
import re
import threading
import uuid
from pathlib import Path

from research.common.paths import INDEXES, REFERENCE, SPLITS

INDEX_PATH = INDEXES / "qdrant_v1"
PRODUCTS_COLLECTION = "v1_codes_2022"          # v1: TNVED_PRODUCTS_COLLECTION ("tnved_products_struct")
CORRECTION_COLLECTION = "v1_correction_split"  # v1: TNVED_SELF_LEARN_PRODUCTS_COLLECTION
EMBED_MODEL = "openai/text-embedding-3-large"  # v1: text-embedding-3-large, dimensions=3072
VECTOR_DIM = 3072
# Not "META.json": Qdrant local keeps its own "meta.json" in the same folder, and macOS file
# names ignore case, so "META.json" overwrote the Qdrant collection configs.
META_FILE = "v1_index_meta.json"
QDRANT_META_FILE = "meta.json"  # written by qdrant_client.local; never write to it


# ---------- copied from v1 (sources named) ----------
def generate_prefixes(code: str) -> list[str]:
    """data_pipeline/data_embedding/tnved_products_embeddings.py:generate_prefixes (verbatim)."""
    return [code[:l] for l in (2, 4, 6, 9) if len(code) >= l] + [code]


def preprocess_text(text) -> str:
    """data_pipeline/data_processing/analysis.ipynb:preprocess_text (verbatim)."""
    text = str(text).lower()
    text = text.replace(":", " > ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------- our mapping ----------
def v1_name(row: dict) -> str:
    """Site-style name: the full hierarchy joined with ': ' (the form v1 showed in answers)."""
    return re.sub(r"\s+:\s+", ": ", row["full_name"]).strip()


def load_code_rows(path: Path = REFERENCE / "codes.csv") -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def product_records(rows: list[dict]) -> list[dict]:
    """One record per code: id, text to embed, payload (v1 field names)."""
    out = []
    for i, r in enumerate(rows):
        code = r["code"]
        name = v1_name(r)
        out.append({
            "id": i,
            "text": preprocess_text(name),
            "payload": {
                "ТН ВЭД": code,
                "Наименование продукции": name,
                "Ед. изм.": r.get("unit") or None,   # gap: 2022 PDF supplementary unit, not the site basic unit
                "prefixes": generate_prefixes(code),
            },
        })
    return out


def correction_records(path: Path = SPLITS / "correction.csv") -> list[dict]:
    """Expert-correction index content = the correction split only (300 pairs).

    v1 (llm/self_learn/self_learn.py) embedded the raw description and stored
    {"ТН ВЭД": code, "Наименование продукции": description} with uuid4 ids.
    We use uuid5(pair_id) ids, so a rebuild never adds duplicates.
    """
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [{
        "id": str(uuid.uuid5(uuid.NAMESPACE_URL, "tnved-correction/" + r["pair_id"])),
        "text": r["text"],
        "payload": {"ТН ВЭД": r["code"], "Наименование продукции": r["text"], "pair_id": r["pair_id"]},
    } for r in rows]


def texts_hash(records: list[dict]) -> str:
    h = hashlib.sha256()
    for r in records:
        h.update(str(r["id"]).encode())
        h.update(b"\t")
        h.update(r["text"].encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


# ---------- local embedded Qdrant (one client per path per process) ----------
_CLIENTS: dict[str, object] = {}
_CLIENT_LOCK = threading.Lock()


def open_client(path: Path | str = INDEX_PATH):
    """QdrantClient(path=...) allows one instance per folder per process, so cache it."""
    from qdrant_client import QdrantClient

    key = str(path)
    with _CLIENT_LOCK:
        if key not in _CLIENTS:
            _CLIENTS[key] = QdrantClient(location=":memory:") if key == ":memory:" else QdrantClient(path=key)
        return _CLIENTS[key]
