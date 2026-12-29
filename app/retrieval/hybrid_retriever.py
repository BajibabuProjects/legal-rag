from time import perf_counter

from qdrant_client import QdrantClient, models
from fastembed import SparseTextEmbedding
from app.retrieval.cached_embeddings import embed_query

from app.config import settings
from app.core.observability import trace

client = QdrantClient(url=settings.qdrant_url)

sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

COLLECTION = settings.qdrant_hybrid_collection


@trace(name="hybrid-search")
def retrieve_documents(query: str, k: int = 3, candidate_k: int = 10):

    start = perf_counter()

    # Dense query embedding
    dense_start = perf_counter()

    dense_vector = embed_query(query)

    dense_ms = (perf_counter() - dense_start) * 1000

    # Sparse query embedding
    sparse_start = perf_counter()

    sparse_vector = next(sparse_model.query_embed(query))

    sparse_ms = (perf_counter() - sparse_start) * 1000

    # Prepare dense search
    prefetch = [models.Prefetch(query=dense_vector, using="dense", limit=candidate_k)]

    # Add sparse search if terms exist
    if len(sparse_vector.indices) > 0:

        prefetch.append(
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_vector.indices.tolist(),
                    values=sparse_vector.values.tolist(),
                ),
                using="sparse",
                limit=candidate_k,
            )
        )

    # Execute retrieval
    search_start = perf_counter()

    if len(prefetch) == 1:

        response = client.query_points(
            collection_name=COLLECTION,
            query=dense_vector,
            using="dense",
            limit=k,
            with_payload=True,
            with_vectors=False,
        )

    else:

        response = client.query_points(
            collection_name=COLLECTION,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k,
            with_payload=True,
            with_vectors=False,
        )

    search_ms = (perf_counter() - search_start) * 1000

    total_ms = (perf_counter() - start) * 1000

    print("\n--- Hybrid Retrieval Metrics ---")

    print(f"Dense embedding: {dense_ms:.2f} ms")
    print(f"Sparse embedding: {sparse_ms:.2f} ms")
    print(f"Search and fusion: {search_ms:.2f} ms")
    print(f"Total retrieval: {total_ms:.2f} ms")

    return response.points


if __name__ == "__main__":

    query = input("Enter your question: ")

    results = retrieve_documents(query)

    for rank, point in enumerate(results, 1):

        print(f"\nRank: {rank}")
        print(f"Score: {point.score:.4f}")
        print("Metadata:", point.payload["metadata"])
        print("Content:", point.payload["page_content"])
