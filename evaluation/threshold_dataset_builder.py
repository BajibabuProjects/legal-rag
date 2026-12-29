import json

from pathlib import Path

from app.retrieval.hybrid_retriever import retrieve_documents as hybrid_retrieve

from app.retrieval.reranker import rerank_documents

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "golden_dataset.json"
OUTPUT_PATH = BASE_DIR / "threshold_dataset.json"


def build_threshold_dataset():

    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    records = []

    for index, item in enumerate(dataset, start=1):

        question = item["question"]

        print(f"\nProcessing {index}/{len(dataset)}")
        print(f"Question: {question}")

        # Retrieve hybrid candidates
        candidates = hybrid_retrieve(query=question, k=10, candidate_k=10)

        # Rerank without applying relevance filter
        ranked_results = rerank_documents(query=question, points=candidates, k=3)

        chunks = [
            {
                "chunk_id": result["metadata"]["chunk_id"],
                "section": result["metadata"]["section"],
                "rerank_score": float(result["rerank_score"]),
            }
            for result in ranked_results
        ]

        record = {
            "id": item["id"],
            "question": question,
            "answerable": item["answerable"],
            "expected_chunk_ids": item["expected_chunk_ids"],
            "chunks": chunks,
        }

        records.append(record)

        print(json.dumps(record, indent=4))

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4)

    print(f"\nDataset saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_threshold_dataset()
