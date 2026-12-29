import json

from pathlib import Path
from time import perf_counter

from app.generation.advanced_generator import generate_answer

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "golden_dataset.json"
OUTPUT_PATH = BASE_DIR / "generation_dataset.json"


def build_dataset():

    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    records = []

    for index, item in enumerate(dataset, start=1):

        print(f"\nEvaluating {index}/{len(dataset)}")
        print(f"Question: {item['question']}")

        start = perf_counter()

        response = generate_answer(item["question"], include_context=True)

        latency_ms = (perf_counter() - start) * 1000

        record = {
            "id": item["id"],
            "user_input": item["question"],
            "response": response["answer"],
            "reference": item["expected_answer"],
            "retrieved_contexts": response.get("retrieved_contexts", []),
            "citations": response["citations"],
            "expected_answerable": item["answerable"],
            "predicted_answerable": response["is_answerable"],
            "fallback_reason": response["fallback_reason"],
            "latency_ms": latency_ms,
        }

        records.append(record)

        print(f"Answer: {response['answer']}")
        print(f"Latency: {latency_ms:.2f} ms")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4, ensure_ascii=False)

    print(f"\nTotal records: {len(records)}")
    print(f"Dataset saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_dataset()
