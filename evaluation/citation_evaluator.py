import json
import re

from pathlib import Path
from statistics import mean

BASE_DIR = Path(__file__).resolve().parent

GOLDEN_PATH = BASE_DIR / "golden_dataset.json"
GENERATION_PATH = BASE_DIR / "generation_dataset.json"
OUTPUT_PATH = BASE_DIR / "citation_results.json"


def extract_chunk_ids(citations):

    chunk_ids = set()

    for citation in citations:

        section = citation.get("section", "")

        match = re.match(r"^\s*(\d+)\.", section)

        if match:
            chunk_ids.add(int(match.group(1)))

    return chunk_ids


def evaluate_citations():

    with open(GOLDEN_PATH, encoding="utf-8") as file:
        golden_dataset = json.load(file)

    with open(GENERATION_PATH, encoding="utf-8") as file:
        generation_dataset = json.load(file)

    golden_map = {record["id"]: record for record in golden_dataset}

    results = []

    for record in generation_dataset:

        golden = golden_map[record["id"]]

        if not golden["answerable"]:
            continue

        expected_ids = set(golden["expected_chunk_ids"])

        citations = record["citations"]

        cited_ids = extract_chunk_ids(citations)

        correct_ids = expected_ids & cited_ids

        precision = len(correct_ids) / len(cited_ids) if cited_ids else 0.0

        recall = len(correct_ids) / len(expected_ids) if expected_ids else 0.0

        exact_match = expected_ids == cited_ids

        result = {
            "id": record["id"],
            "question": record["user_input"],
            "expected_ids": sorted(expected_ids),
            "cited_ids": sorted(cited_ids),
            "correct_ids": sorted(correct_ids),
            "citation_precision": precision,
            "citation_recall": recall,
            "has_citations": bool(citations),
            "exact_match": exact_match,
        }

        results.append(result)

        print(json.dumps(result, indent=4))

    if not results:
        raise ValueError("No answerable records")

    summary = {
        "total_evaluated": len(results),
        "average_citation_precision": mean(r["citation_precision"] for r in results),
        "average_citation_recall": mean(r["citation_recall"] for r in results),
        "citation_coverage": mean(r["has_citations"] for r in results),
        "exact_citation_match": mean(r["exact_match"] for r in results),
    }

    output = {"summary": summary, "results": results}

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\n--- Citation Evaluation Summary ---")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    evaluate_citations()
