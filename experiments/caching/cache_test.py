import logging
from time import perf_counter

from app.core.cache import cache

logging.basicConfig(level=logging.INFO)


def test_cache():

    print("Redis healthy:", cache.health_check())

    key = cache.generate_key(
        "answer", query="What is the termination notice period?", document_version="v1"
    )

    print("Generated key:", key)

    # Remove any previous test value
    cache.delete(key)

    # Test cache miss
    result = cache.get(key)

    print("Before storing:", result)

    # Store sample answer
    answer = {
        "answer": "90 days prior written notice",
        "citations": [{"section": "Termination for Convenience", "page": 1}],
    }

    stored = cache.set(key=key, value=answer, ttl=60)

    print("Stored:", stored)

    # Test cache hit
    start = perf_counter()

    result = cache.get(key)

    latency_ms = (perf_counter() - start) * 1000

    print("Cached result:", result)
    print(f"Cache latency: {latency_ms:.2f} ms")

    # Check remaining TTL
    print("Remaining TTL:", cache.client.ttl(key))

    # Test deletion
    cache.delete(key)

    print("After deletion:", cache.get(key))


if __name__ == "__main__":

    try:
        test_cache()
    finally:
        cache.close()
