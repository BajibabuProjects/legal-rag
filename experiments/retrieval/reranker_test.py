from time import perf_counter
from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu")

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

    pairs = [(query, document) for document in documents]

    start = perf_counter()

    scores = model.predict(pairs)

    latency_ms = (perf_counter() - start) * 1000

    ranked_results = sorted(
        zip(documents, scores), key=lambda item: item[1], reverse=True
    )

    print("\nQuery:", query)
    print(f"Reranking latency: {latency_ms:.2f} ms")

    for rank, (document, score) in enumerate(ranked_results, 1):

        print(f"\nRank: {rank}")
        print(f"Score: {score:.4f}")
        print("Document:", document)
