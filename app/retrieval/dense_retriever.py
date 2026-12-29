from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from app.config import settings
from time import perf_counter

embeddings = OpenAIEmbeddings(
    model=settings.embedding_model, api_key=settings.openai_api_key
)

vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url=settings.qdrant_url,
    collection_name=settings.qdrant_advanced_collection,
)


def retrieve_documents(query: str, k: int = 3):

    start = perf_counter()

    # Step 1: Generate query embedding
    embedding_start = perf_counter()

    query_vector = embeddings.embed_query(query)

    embedding_ms = (perf_counter() - embedding_start) * 1000

    # Step 2: Vector similarity search
    search_start = perf_counter()

    results = vector_store.similarity_search_with_score_by_vector(
        embedding=query_vector, k=k
    )

    search_ms = (perf_counter() - search_start) * 1000

    total_ms = (perf_counter() - start) * 1000

    print("\n--- Performance Metrics ---")
    print(f"Embedding latency: {embedding_ms:.2f} ms")
    print(f"Vector search latency: {search_ms:.2f} ms")
    print(f"Total retrieval latency: {total_ms:.2f} ms")

    return results


if __name__ == "__main__":

    query = input("Enter your question: ")

    results = retrieve_documents(query)

    for rank, (document, score) in enumerate(results, 1):

        print(f"\nRank: {rank}")
        print(f"Score: {score:.4f}")
        print("Metadata:", document.metadata)
        print("Content:", document.page_content)
