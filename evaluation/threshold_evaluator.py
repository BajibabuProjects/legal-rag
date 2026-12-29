import json

from pathlib import Path
from statistics import mean

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "threshold_dataset.json"
OUTPUT_PATH = BASE_DIR / "threshold_results.json"


def evaluate_threshold(dataset, threshold):

    precisions = []
    recalls = []

    false_rejections = 0
    correct_rejections = 0
    answerable_count = 0
    unanswerable_count = 0
    total_accepted_chunks = 0

    for record in dataset:

        expected_ids = set(record["expected_chunk_ids"])

        accepted_ids = {
            chunk["chunk_id"]
            for chunk in record["chunks"]
            if chunk["rerank_score"] >= threshold
        }

        total_accepted_chunks += len(accepted_ids)

        if record["answerable"]:

            answerable_count += 1

            correct_ids = expected_ids & accepted_ids

            precision = len(correct_ids) / len(accepted_ids) if accepted_ids else 0.0

            recall = len(correct_ids) / len(expected_ids) if expected_ids else 0.0

            precisions.append(precision)
            recalls.append(recall)

            if not accepted_ids:
                false_rejections += 1

        else:

            unanswerable_count += 1

            if not accepted_ids:
                correct_rejections += 1

    return {
        "threshold": threshold,
        "precision": mean(precisions),
        "recall": mean(recalls),
        "false_rejection_rate": (false_rejections / answerable_count),
        "unanswerable_rejection_rate": (correct_rejections / unanswerable_count),
        "average_accepted_chunks": (total_accepted_chunks / len(dataset)),
    }


def run_evaluation():

    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    # Test thresholds from -12 to +10
    # using increments of 0.25

    thresholds = [i / 4 for i in range(-48, 41)]

    results = [evaluate_threshold(dataset, threshold) for threshold in thresholds]

    print(
        f"{'Threshold':>10}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'Rejection':>12}"
        f"{'False Reject':>15}"
        f"{'Avg Chunks':>12}"
    )

    print("-" * 71)

    for result in results:

        print(
            f"{result['threshold']:>10.2f}"
            f"{result['precision']:>12.2%}"
            f"{result['recall']:>10.2%}"
            f"{result['unanswerable_rejection_rate']:>12.2%}"
            f"{result['false_rejection_rate']:>15.2%}"
            f"{result['average_accepted_chunks']:>12.2f}"
        )

    # Preserve all expected evidence and reject
    # all unanswerable queries on this dataset.

    eligible_results = [
        result
        for result in results
        if result["recall"] == 1.0
        and result["unanswerable_rejection_rate"] == 1.0
        and result["false_rejection_rate"] == 0.0
    ]

    best = None

    if eligible_results:

        best = max(
            eligible_results,
            key=lambda result: (result["precision"], -result["threshold"]),
        )

    output = {
        "current_threshold": evaluate_threshold(dataset, -7.0),
        "recommended_threshold": best,
        "results": results,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\n--- Current Threshold ---")

    print(json.dumps(output["current_threshold"], indent=4))

    print("\n--- Recommended Threshold ---")

    print(json.dumps(best, indent=4))


if __name__ == "__main__":
    run_evaluation()
