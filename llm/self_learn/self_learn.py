import gc
import math
import uuid
from typing import List, Tuple

from langchain_openai import OpenAIEmbeddings
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from configs import EMBEDDING_MODEL, TNVED_SELF_LEARN_PRODUCTS_COLLECTION, VECTOR_DIM


# ------------------------------------ EXPERT CODE CORRECTION ------------------------------------
async def upsert_self_learn_products(
    name: str, code: str, collection_name: str = TNVED_SELF_LEARN_PRODUCTS_COLLECTION
):
    qdrant = AsyncQdrantClient(host="localhost", port=6333, timeout=60)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, dimensions=VECTOR_DIM)
    query_vector = embeddings.embed_query(name)

    if not await qdrant.collection_exists(collection_name):
        await qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=len(query_vector), distance=Distance.COSINE
            ),
        )

    point = PointStruct(
        id=uuid.uuid4().hex,
        vector=query_vector,
        payload={"ТН ВЭД": code, "Наименование продукции": name},
    )

    await qdrant.upsert(collection_name=collection_name, points=[point])
    return True


# ------------------------------------ EXCEL FILE UPLOADING ------------------------------------
async def upsert_self_learn_products_batch(
    items: List[Tuple[str, str]],
    batch_size: int = 100,
    collection_name: str = TNVED_SELF_LEARN_PRODUCTS_COLLECTION,
) -> int:
    """
    Разбивает добавление в Qdrant на батчи.
    Возвращает общее количество добавленных векторов.
    """

    qdrant = AsyncQdrantClient(host="localhost", port=6333, timeout=300)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, dimensions=VECTOR_DIM)

    if not await qdrant.collection_exists(collection_name):
        await qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )

    total_upserted = 0
    num_batches = math.ceil(len(items) / batch_size)

    for i in range(num_batches):
        batch = items[i * batch_size : (i + 1) * batch_size]
        texts = [name for name, _ in batch]

        try:
            print(f"Векторизация {len(texts)} описаний")
            vectors = embeddings.embed_documents(texts)
        except Exception as e:
            print(f"Ошибка при векторизации: {e}")
            raise

        points = [
            PointStruct(
                id=uuid.uuid4().hex,
                vector=vector,
                payload={"ТН ВЭД": code, "Наименование продукции": name},
            )
            for (name, code), vector in zip(batch, vectors)
        ]

        await qdrant.upsert(collection_name=collection_name, points=points)
        total_upserted += len(points)

        # ⚠️ Free memory
        del texts, vectors, points, batch
        gc.collect()

    return total_upserted
