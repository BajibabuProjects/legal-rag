import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

GOLDEN_PATH = BASE_DIR / "golden_dataset.json"
GENERATION_PATH = BASE_DIR / "generation_dataset.json"


def update_references():

    with open(GOLDEN_PATH, encoding="utf-8") as file:
        golden_dataset = json.load(file)

    with open(GENERATION_PATH, encoding="utf-8") as file:
        generation_dataset = json.load(file)

    golden_map = {record["id"]: record for record in golden_dataset}

    updated_count = 0

    for record in generation_dataset:

        golden_record = golden_map[record["id"]]

        if record["user_input"] != golden_record["question"]:
            raise ValueError(f"Question mismatch: {record['id']}")

        new_reference = golden_record["expected_answer"]

        if record["reference"] != new_reference:

            record["reference"] = new_reference

            updated_count += 1

            print(f"Updated reference: {record['id']}")

    with open(GENERATION_PATH, "w", encoding="utf-8") as file:
        json.dump(generation_dataset, file, indent=4, ensure_ascii=False)

    print(f"\nUpdated references: {updated_count}")
    print("Generated answers remain unchanged")


if __name__ == "__main__":
    update_references()
