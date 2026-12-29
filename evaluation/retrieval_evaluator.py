import json

from pathlib import Path
from time import perf_counter
from statistics import mean, median, quantiles

from evaluation.retrieval_adapters import PIPELINES

from evaluation.metrics import (
    hit_at_k,
    reciprocal_rank_at_k,
    precision_at_k,
    recall_at_k,
)

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "golden_dataset.json"

K = 3


def load_dataset():

    with open(DATASET_PATH, encoding="utf-8") as file:
        return json.load(file)


def evaluate_pipeline(name, retriever, dataset):

    records = []

    for item in dataset:

        question = item["question"]

        print(f"\n{name}: {item['id']} - {question}")

        start = perf_counter()

        retrieved_ids = retriever(question, k=K)

        latency_ms = (perf_counter() - start) * 1000

        record = {
            "id": item["id"],
            "question": question,
            "category": item["category"],
            "answerable": item["answerable"],
            "expected_ids": item["expected_chunk_ids"],
            "retrieved_ids": retrieved_ids,
            "latency_ms": latency_ms,
        }

        if item["answerable"]:

            expected_ids = item["expected_chunk_ids"]

            record.update(
                {
                    "hit": hit_at_k(expected_ids, retrieved_ids, K),
                    "rr": reciprocal_rank_at_k(expected_ids, retrieved_ids, K),
                    "precision": precision_at_k(expected_ids, retrieved_ids, K),
                    "recall": recall_at_k(expected_ids, retrieved_ids, K),
                }
            )

        records.append(record)

    return records


def run_evaluation():

    dataset = load_dataset()

    all_results = {}

    for name, retriever in PIPELINES.items():

        print(f"\n{'=' * 50}")
        print(f"Evaluating pipeline: {name}")
        print(f"{'=' * 50}")

        # Warm up the retrieval pipeline
        retriever(dataset[0]["question"], k=K)

        records = evaluate_pipeline(name, retriever, dataset)

        summary = summarize_results(records)

        all_results[name] = {"summary": summary, "records": records}

    output_path = BASE_DIR / "retrieval_results.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(all_results, file, indent=4)

    print("\n===== FINAL EVALUATION RESULTS =====")

    for name, result in all_results.items():

        print(f"\nPipeline: {name}")

        print(json.dumps(result["summary"], indent=4))

    print(f"\nResults saved to: {output_path}")


def summarize_results(records):

    answerable = [r for r in records if r["answerable"]]

    unanswerable = [r for r in records if not r["answerable"]]

    latencies = [r["latency_ms"] for r in records]

    rejected = [r for r in unanswerable if not r["retrieved_ids"]]

    false_rejections = [r for r in answerable if not r["retrieved_ids"]]

    return {
        "total_queries": len(records),
        "hit_at_3": mean(r["hit"] for r in answerable),
        "mrr_at_3": mean(r["rr"] for r in answerable),
        "precision_at_3": mean(r["precision"] for r in answerable),
        "recall_at_3": mean(r["recall"] for r in answerable),
        "unanswerable_rejection_rate": (
            len(rejected) / len(unanswerable) if unanswerable else None
        ),
        "answerable_false_rejection_rate": (len(false_rejections) / len(answerable)),
        "avg_latency_ms": mean(latencies),
        "p50_latency_ms": median(latencies),
        "p95_latency_ms": (
            quantiles(latencies, n=100, method="inclusive")[94]
            if len(latencies) > 1
            else latencies[0]
        ),
    }


if __name__ == "__main__":

    run_evaluation()
