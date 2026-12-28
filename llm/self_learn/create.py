from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

qdrant = QdrantClient(host="localhost", port=6333, timeout=60)

if not qdrant.collection_exists("tnved_self_learn_products"):
    qdrant.create_collection(
        collection_name="tnved_self_learn_products",
        vectors_config=VectorParams(size=3072, distance=Distance.COSINE),
    )
