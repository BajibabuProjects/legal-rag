import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

RESULTS_PATH = BASE_DIR / "generation_results.json"


def analyze_results():

    with open(RESULTS_PATH, encoding="utf-8") as file:
        data = json.load(file)

    results = [
        record for record in data["results"] if record["correctness"] is not None
    ]

    results.sort(key=lambda record: record["correctness"])

    for record in results:

        print("\n" + "=" * 70)

        print(f"ID: {record['id']}")
        print(f"Question: {record['question']}")

        print(f"\nReference: {record['reference']}")
        print(f"\nGenerated answer: {record['answer']}")

        print(f"\nFaithfulness: {record['faithfulness']:.4f}")
        print(f"Correctness: {record['correctness']:.4f}")
        print(f"Relevance: {record['relevance']:.4f}")

        if record["correctness"] < 0.95:
            print("STATUS: Needs investigation")
        else:
            print("STATUS: Passed")


if __name__ == "__main__":
    analyze_results()
