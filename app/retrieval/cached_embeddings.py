from time import perf_counter

from langchain_openai import OpenAIEmbeddings

from app.config import settings
from app.core.cache import cache
from app.core.observability import trace

dense_model = OpenAIEmbeddings(
    model=settings.embedding_model, api_key=settings.openai_api_key
)


@trace(name="query-embedding")
def embed_query(query: str) -> list[float]:

    start = perf_counter()

    key = cache.generate_key(
        "embedding", model=settings.embedding_model, query=query, scope="local-demo"
    )

    cached_vector = cache.get(key)

    if cached_vector is not None:

        latency_ms = (perf_counter() - start) * 1000

        print("Embedding cache: HIT")
        print(f"Embedding latency: {latency_ms:.2f} ms")

        return cached_vector

    print("Embedding cache: MISS")

    vector = dense_model.embed_query(query)

    cache.set(key=key, value=vector, ttl=settings.embedding_cache_ttl)

    latency_ms = (perf_counter() - start) * 1000

    print(f"Embedding latency: {latency_ms:.2f} ms")

    return vector
