from time import perf_counter
from statistics import mean

from app.core.cache import cache

from app.generation.cached_generator import generate_answer, answer_cache_key


def run_benchmark():

    question = "What is the termination notice period?"

    key = answer_cache_key(question)

    cache.delete(key)

    timings = []
    responses = []

    for i in range(5):

        print(f"\n--- Request {i + 1} ---")

        start = perf_counter()

        response = generate_answer(question)

        elapsed = (perf_counter() - start) * 1000

        timings.append(elapsed)
        responses.append(response)

        print("Answer:", response["answer"])
        print("Citations:", response["citations"])
        print(f"Total latency: {elapsed:.2f} ms")

    miss_latency = timings[0]
    hit_latency = mean(timings[1:])

    print("\n--- Answer Cache Benchmark ---")

    print(f"Cache miss: {miss_latency:.2f} ms")
    print(f"Average cache hit: {hit_latency:.2f} ms")

    print("Responses identical:", all(r == responses[0] for r in responses))

    if hit_latency > 0:

        print(f"Speedup: " f"{miss_latency / hit_latency:.2f}x")

        print(f"Latency reduction: " f"{(1 - hit_latency / miss_latency) * 100:.2f}%")


if __name__ == "__main__":
    run_benchmark()
