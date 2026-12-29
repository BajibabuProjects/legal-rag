from time import perf_counter

import numpy as np

from fastembed.rerank.cross_encoder import TextCrossEncoder
from app.core.observability import trace

model = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2", threads=4)


@trace(name="cross-encoder-reranking")
def rerank_documents(query: str, points, k: int = 3):

    if not points:
        return []

    start = perf_counter()

    documents = [point.payload["page_content"] for point in points]

    scores = list(model.rerank(query, documents))

    if len(scores) != len(points):
        raise ValueError("Reranker score count mismatch")

    if not np.isfinite(scores).all():
        raise ValueError("Invalid reranker scores")

    results = []

    for point, score in zip(points, scores):

        results.append(
            {
                "id": str(point.id),
                "content": point.payload["page_content"],
                "metadata": point.payload["metadata"],
                "hybrid_score": point.score,
                "rerank_score": float(score),
            }
        )

    results.sort(key=lambda item: item["rerank_score"], reverse=True)

    latency_ms = (perf_counter() - start) * 1000

    print("\n--- Reranking Metrics ---")
    print(f"Candidates: {len(points)}")
    print(f"Reranking latency: {latency_ms:.2f} ms")

    return results[:k]
