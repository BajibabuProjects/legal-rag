from time import perf_counter
from statistics import mean, median, quantiles

from baseline.retriever import retrieve_documents as baseline_retrieve

from app.retrieval.dense_retriever import retrieve_documents as advanced_retrieve

QUERY = "What is the notice period " "for termination for convenience?"

RUNS = 20


def benchmark():

    baseline_times = []
    advanced_times = []

    # Warm-up requests
    baseline_retrieve(QUERY)
    advanced_retrieve(QUERY)

    for i in range(RUNS):

        # Alternate execution order
        pipelines = [
            (baseline_retrieve, baseline_times),
            (advanced_retrieve, advanced_times),
        ]

        if i % 2:
            pipelines.reverse()

        for retriever, latencies in pipelines:

            start = perf_counter()

            retriever(QUERY)

            elapsed = (perf_counter() - start) * 1000

            latencies.append(elapsed)

    print_metrics("Baseline", baseline_times)
    print_metrics("Advanced", advanced_times)


def print_metrics(name, latencies):

    print(f"\n--- {name} Benchmark ---")

    print(f"Requests: {len(latencies)}")
    print(f"Average: {mean(latencies):.2f} ms")
    print(f"Minimum: {min(latencies):.2f} ms")
    print(f"Maximum: {max(latencies):.2f} ms")
    print(f"P50: {median(latencies):.2f} ms")

    p95 = quantiles(latencies, n=100, method="inclusive")[94]

    print(f"P95: {p95:.2f} ms")


if __name__ == "__main__":
    benchmark()
