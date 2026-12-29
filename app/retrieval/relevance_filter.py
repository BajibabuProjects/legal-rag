from app.config import settings
from app.core.observability import trace


@trace(name="relevance-filter")
def filter_relevant_documents(results: list):

    threshold = settings.rerank_score_threshold

    relevant_results = [
        result for result in results if result["rerank_score"] >= threshold
    ]

    print("\n--- Relevance Filter Metrics ---")
    print(f"Threshold: {threshold}")
    print(f"Input chunks: {len(results)}")
    print(f"Accepted chunks: {len(relevant_results)}")
    print(f"Rejected chunks: " f"{len(results) - len(relevant_results)}")

    return relevant_results
