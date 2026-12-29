from time import perf_counter

from qdrant_client import QdrantClient, models
from fastembed import SparseTextEmbedding

from app.config import settings

client = QdrantClient(url=settings.qdrant_url)

sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

COLLECTION = settings.qdrant_hybrid_collection


def retrieve_documents(query: str, k: int = 3):

    start = perf_counter()

    # Step 1: Generate sparse query vector
    embedding_start = perf_counter()

    query_vector = next(sparse_model.query_embed(query))

    embedding_ms = (perf_counter() - embedding_start) * 1000

    # Step 2: Search sparse index
    search_start = perf_counter()

    if len(query_vector.indices) == 0:
        results = []
    else:
        response = client.query_points(
            collection_name=COLLECTION,
            query=models.SparseVector(
                indices=query_vector.indices.tolist(),
                values=query_vector.values.tolist(),
            ),
            using="sparse",
            limit=k,
            with_payload=True,
            with_vectors=False,
        )

        results = response.points

    search_ms = (perf_counter() - search_start) * 1000

    total_ms = (perf_counter() - start) * 1000

    print("\n--- Sparse Retrieval Metrics ---")

    print(f"Embedding latency: {embedding_ms:.2f} ms")
    print(f"Search latency: {search_ms:.2f} ms")
    print(f"Total retrieval latency: {total_ms:.2f} ms")

    return results


if __name__ == "__main__":

    query = input("Enter your question: ")

    results = retrieve_documents(query)

    for rank, point in enumerate(results, 1):

        print(f"\nRank: {rank}")
        print(f"Score: {point.score:.4f}")
        print("Metadata:", point.payload["metadata"])
        print("Content:", point.payload["page_content"])
