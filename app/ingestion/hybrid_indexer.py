from uuid import uuid4
from time import perf_counter

from qdrant_client import QdrantClient, models
from langchain_openai import OpenAIEmbeddings
from fastembed import SparseTextEmbedding

from app.config import settings

client = QdrantClient(url=settings.qdrant_url)

dense_model = OpenAIEmbeddings(
    model=settings.embedding_model, api_key=settings.openai_api_key
)

sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
COLLECTION = settings.qdrant_hybrid_collection


def create_collection():

    if client.collection_exists(COLLECTION):
        return

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": models.VectorParams(size=1536, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=False),
                modifier=models.Modifier.IDF,
            )
        },
    )

    print("Hybrid collection created")


def index_documents(chunks):

    start = perf_counter()

    create_collection()

    texts = [chunk.page_content for chunk in chunks]

    # Generate dense embeddings in batch
    dense_start = perf_counter()

    dense_vectors = dense_model.embed_documents(texts)

    dense_ms = (perf_counter() - dense_start) * 1000

    # Generate sparse embeddings locally
    sparse_start = perf_counter()

    sparse_vectors = list(sparse_model.embed(texts))

    sparse_ms = (perf_counter() - sparse_start) * 1000

    points = []

    for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors):

        point = models.PointStruct(
            id=str(uuid4()),
            vector={
                "dense": dense,
                "sparse": models.SparseVector(
                    indices=sparse.indices.tolist(), values=sparse.values.tolist()
                ),
            },
            payload={"page_content": chunk.page_content, "metadata": chunk.metadata},
        )

        points.append(point)

    # Store vectors in Qdrant
    upsert_start = perf_counter()

    client.upsert(collection_name=COLLECTION, points=points, wait=True)

    upsert_ms = (perf_counter() - upsert_start) * 1000

    total_ms = (perf_counter() - start) * 1000

    print("\n--- Hybrid Indexing Metrics ---")

    print(f"Total chunks: {len(points)}")
    print(f"Dense embedding: {dense_ms:.2f} ms")
    print(f"Sparse embedding: {sparse_ms:.2f} ms")
    print(f"Qdrant upsert: {upsert_ms:.2f} ms")
    print(f"Total indexing: {total_ms:.2f} ms")
