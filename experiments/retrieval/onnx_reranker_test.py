from time import perf_counter

import numpy as np

from fastembed.rerank.cross_encoder import TextCrossEncoder

model = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2", threads=4)

documents = [
    "Either party may terminate this agreement "
    "by providing 90 days prior written notice.",
    "Both parties shall maintain confidentiality "
    "for five years following termination.",
    "Customer data shall be retained for " "180 days following termination.",
]

queries = [
    "What is the notice period for termination for convenience?",
    "How can I cancel my contract?",
    "What is the employee vacation policy?",
]

for query in queries:

    start = perf_counter()

    scores = list(model.rerank(query, documents))

    latency_ms = (perf_counter() - start) * 1000

    print("\nQuery:", query)
    print("Raw scores:", scores)
    print(f"Reranking latency: {latency_ms:.2f} ms")

    if not np.isfinite(scores).all():
        print("ERROR: Invalid relevance scores")
        continue

    ranked_results = sorted(
        zip(documents, scores), key=lambda item: item[1], reverse=True
    )

    for rank, (document, score) in enumerate(ranked_results, 1):

        print(f"\nRank: {rank}")
        print(f"Score: {score:.4f}")
        print("Document:", document)
