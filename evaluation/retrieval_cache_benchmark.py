from time import perf_counter
from statistics import mean

from app.core.cache import cache

from app.retrieval.advanced_retriever import retrieve_documents, retrieval_cache_key


def run_benchmark():

    query = "What is the termination notice period?"

    key = retrieval_cache_key(query)

    cache.delete(key)

    timings = []
    responses = []

    for i in range(5):

        print(f"\n--- Request {i + 1} ---")

        start = perf_counter()

        results = retrieve_documents(query)

        elapsed = (perf_counter() - start) * 1000

        timings.append(elapsed)
        responses.append(results)

        print("Retrieved chunks:", len(results))
        print(f"Total latency: {elapsed:.2f} ms")

    miss_latency = timings[0]
    hit_latency = mean(timings[1:])

    print("\n--- Retrieval Cache Benchmark ---")

    print(f"Cache miss: {miss_latency:.2f} ms")
    print(f"Average cache hit: {hit_latency:.2f} ms")

    print("Results identical:", all(r == responses[0] for r in responses))

    if hit_latency > 0:

        print(f"Speedup: " f"{miss_latency / hit_latency:.2f}x")

        print(f"Latency reduction: " f"{(1 - hit_latency / miss_latency) * 100:.2f}%")


if __name__ == "__main__":
    run_benchmark()
