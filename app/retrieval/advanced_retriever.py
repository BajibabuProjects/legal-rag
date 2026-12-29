from time import perf_counter

from app.config import settings
from app.core.cache import cache

from app.retrieval.hybrid_retriever import retrieve_documents as hybrid_retrieve

from app.retrieval.reranker import rerank_documents

from app.retrieval.relevance_filter import filter_relevant_documents
from app.core.exceptions import RetrievalError, ServiceTimeoutError

from openai import APITimeoutError, APIConnectionError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from app.core.observability import trace


def retrieval_cache_key(query: str, k: int = 3, candidate_k: int = 10):

    return cache.generate_key(
        "retrieval",
        query=query,
        scope="local-demo",
        collection=settings.qdrant_hybrid_collection,
        document_version=settings.document_version,
        embedding_model=settings.embedding_model,
        sparse_model="Qdrant/bm25",
        reranker_model="Xenova/ms-marco-MiniLM-L-6-v2",
        threshold=settings.rerank_score_threshold,
        k=k,
        candidate_k=candidate_k,
    )


@trace(name="advanced-retrieval")
def retrieve_documents(query: str, k: int = 3, candidate_k: int = 10):

    start = perf_counter()

    key = retrieval_cache_key(query=query, k=k, candidate_k=candidate_k)

    cached_results = cache.get(key)

    if cached_results is not None:

        print("Retrieval cache: HIT")

        elapsed = (perf_counter() - start) * 1000

        print(f"Retrieval latency: {elapsed:.2f} ms")

        return cached_results

    print("Retrieval cache: MISS")

    try:
        candidates = hybrid_retrieve(
            query=query, k=candidate_k, candidate_k=candidate_k
        )

        results = rerank_documents(query=query, points=candidates, k=k)

        results = filter_relevant_documents(results)

    except APITimeoutError as exc:
        raise ServiceTimeoutError() from exc

    except (APIConnectionError, ResponseHandlingException, UnexpectedResponse) as exc:
        raise RetrievalError() from exc

    cache.set(key=key, value=results, ttl=settings.retrieval_cache_ttl)

    elapsed = (perf_counter() - start) * 1000

    print(f"Advanced retrieval latency: {elapsed:.2f} ms")

    return results


if __name__ == "__main__":

    query = input("Enter your question: ")

    results = retrieve_documents(query)

    for result in results:

        print("\nSection:", result["metadata"]["section"])
        print("Rerank score:", result["rerank_score"])
        print("Content:", result["content"])
