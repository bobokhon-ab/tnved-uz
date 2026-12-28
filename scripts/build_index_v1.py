"""Build the v1-style Qdrant index for the v1 rebuild (research/systems/v1.py).

Main collection: the 12,813 codes of processed/reference/codes.csv, embedded with
openai/text-embedding-3-large (through research.common.llm.embed, OpenRouter), text and
payload as v1 made them (see research/common/v1_index.py).
Optional expert-correction collection: ONLY processed/splits/correction.csv (300 pairs).

Local embedded Qdrant at processed/indexes/qdrant_v1 (qdrant-client 1.13.3, QdrantClient(path=...)).

Usage (from the project root):
  uv run python scripts/build_index_v1.py --dry-run                 # counts, tokens, cost; no calls
  uv run python scripts/build_index_v1.py --yes-spend               # main collection
  uv run python scripts/build_index_v1.py --yes-spend --correction  # main + correction collection
  uv run python scripts/build_index_v1.py --yes-spend --only-correction
  uv run python scripts/build_index_v1.py --repair-meta             # fix a folder built before the META fix
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.common import v1_index as V  # noqa: E402

PRICE_PER_1M = 0.13  # USD, openai/text-embedding-3-large on OpenRouter (plan 5.5, checked Dec 22, 2026)


def count_tokens(texts: list[str]) -> int:
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")  # the tokenizer of text-embedding-3-*
    return sum(len(enc.encode(t)) for t in texts)


def report(name: str, records: list[dict]) -> int:
    texts = [r["text"] for r in records]
    tok = count_tokens(texts)
    print(f"[{name}] texts: {len(texts):,}; tokens (cl100k_base): {tok:,}; "
          f"est. cost at ${PRICE_PER_1M}/1M: ${tok / 1e6 * PRICE_PER_1M:.4f}")
    for r in records[:2]:
        print(f"  e.g. id={r['id']}: {r['text'][:140]!r}")
    return tok


def build(client, collection: str, records: list[dict], model: str, batch: int, force: bool) -> dict:
    from qdrant_client.models import Distance, PointStruct, VectorParams

    from research.common import llm

    if client.collection_exists(collection):
        n = client.count(collection).count
        if not force and n == len(records):
            print(f"[{collection}] exists with {n} points; skip (use --force to rebuild).")
            return {"skipped": True, "points": n}
        client.delete_collection(collection)
    client.create_collection(collection, vectors_config=VectorParams(size=V.VECTOR_DIM, distance=Distance.COSINE))

    tokens, cost, t0 = 0, 0.0, time.time()
    for s in range(0, len(records), batch):
        part = records[s:s + batch]
        res = llm.embed([r["text"] for r in part], model=model)
        if len(res.vectors) != len(part):
            raise RuntimeError(f"embed returned {len(res.vectors)} vectors for {len(part)} texts")
        if len(res.vectors[0]) != V.VECTOR_DIM:
            raise RuntimeError(f"vector size {len(res.vectors[0])}, expected {V.VECTOR_DIM}")
        tokens += res.tokens or 0
        cost += res.cost_usd or 0.0
        client.upsert(collection, points=[
            PointStruct(id=r["id"], vector=[float(x) for x in v], payload=r["payload"]) for r, v in zip(part, res.vectors)
        ])
        print(f"[{collection}] {min(s + batch, len(records)):,}/{len(records):,}", flush=True)
    n = client.count(collection).count
    assert n == len(records), (n, len(records))
    return {"points": n, "embed_tokens": tokens, "cost_usd": round(cost, 6), "seconds": round(time.time() - t0, 1)}


def repair_meta(path: Path) -> None:
    """Fix a folder where our old "META.json" overwrote Qdrant's "meta.json" (macOS ignores case).

    Moves our build info to V.META_FILE and writes Qdrant's collection configs again.
    The points are in collection/<name>/storage.sqlite and stay as they are. No API call.
    """
    from qdrant_client.http import models as rest
    from qdrant_client.local.qdrant_local import to_dict

    qpath = path / V.QDRANT_META_FILE
    meta = json.loads(qpath.read_text(encoding="utf-8"))
    cols = meta.get("collections", {})
    if cols and all("vectors" in c for c in cols.values()):
        print(f"{qpath} is a valid Qdrant meta file; nothing to repair.")
        return
    if "embed_model" not in meta:
        sys.exit(f"{qpath}: unknown content, not repaired")
    (path / V.META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    vec = rest.VectorParams(size=meta.get("vector_dim", V.VECTOR_DIM), distance=rest.Distance.COSINE)
    qmeta = {"collections": {name: to_dict(rest.CreateCollection(vectors=vec, sparse_vectors=None))
                             for name in cols if (path / "collection" / name).is_dir()},
             "aliases": meta.get("aliases") or {}}
    qpath.write_text(json.dumps(qmeta), encoding="utf-8")
    print(f"build info -> {path / V.META_FILE}; Qdrant configs -> {qpath}: {sorted(qmeta['collections'])}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print counts, tokens and cost; no calls")
    ap.add_argument("--yes-spend", action="store_true", help="required for a real (paid) build")
    ap.add_argument("--correction", action="store_true", help="also build the correction-split collection")
    ap.add_argument("--only-correction", action="store_true", help="build only the correction collection")
    ap.add_argument("--force", action="store_true", help="rebuild collections that already exist")
    ap.add_argument("--batch", type=int, default=100, help="texts per embedding call (v1 used 100)")
    ap.add_argument("--model", default=V.EMBED_MODEL)
    ap.add_argument("--path", default=str(V.INDEX_PATH))
    ap.add_argument("--repair-meta", action="store_true", help="fix a folder built with the old META.json name")
    a = ap.parse_args(argv)
    if a.repair_meta:
        repair_meta(Path(a.path))
        return

    do_main = not a.only_correction
    do_corr = a.correction or a.only_correction
    prod = V.product_records(V.load_code_rows()) if do_main else []
    corr = V.correction_records() if do_corr else []

    total = 0
    if do_main:
        total += report(V.PRODUCTS_COLLECTION, prod)
    if do_corr:
        total += report(V.CORRECTION_COLLECTION, corr)
    print(f"[total] tokens: {total:,}; est. cost: ${total / 1e6 * PRICE_PER_1M:.4f} (model {a.model})")
    if a.dry_run:
        return
    if not a.yes_spend:
        sys.exit("Paid build: add --yes-spend (or use --dry-run).")

    Path(a.path).mkdir(parents=True, exist_ok=True)
    client = V.open_client(a.path)
    meta_path = Path(a.path) / V.META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update({"embed_model": a.model, "vector_dim": V.VECTOR_DIM, "distance": "cosine"})
    for name, recs in ((V.PRODUCTS_COLLECTION, prod), (V.CORRECTION_COLLECTION, corr)):
        if not recs:
            continue
        info = build(client, name, recs, a.model, a.batch, a.force)
        if not info.get("skipped"):
            info.update(texts_hash=V.texts_hash(recs), built=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            meta.setdefault("collections", {})[name] = info
        print(f"[{name}] {info}")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"meta -> {meta_path}")


if __name__ == "__main__":
    main()
