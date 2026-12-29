from time import perf_counter

from app.config import settings
from app.core.cache import cache
from app.retrieval.cached_embeddings import embed_query


def run_benchmark():

    query = "What is the termination notice period?"

    key = cache.generate_key(
        "embedding", model=settings.embedding_model, query=query, scope="local-demo"
    )

    cache.delete(key)

    timings = []
    vectors = []

    for i in range(5):

        print(f"\n--- Request {i + 1} ---")

        start = perf_counter()

        vector = embed_query(query)

        elapsed = (perf_counter() - start) * 1000

        timings.append(elapsed)
        vectors.append(vector)

        print("Vector dimensions:", len(vector))
        print(f"Total latency: {elapsed:.2f} ms")

    miss_latency = timings[0]
    hit_latency = sum(timings[1:]) / 4

    print("\n--- Benchmark Summary ---")

    print(f"First request: {miss_latency:.2f} ms")
    print(f"Repeated request average: {hit_latency:.2f} ms")

    print("Vectors identical:", all(v == vectors[0] for v in vectors))

    if hit_latency > 0:

        print(f"Observed speedup: " f"{miss_latency / hit_latency:.2f}x")

        print(f"Latency reduction: " f"{(1 - hit_latency / miss_latency) * 100:.2f}%")


if __name__ == "__main__":
    run_benchmark()
