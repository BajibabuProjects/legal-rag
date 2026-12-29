from fastembed import SparseTextEmbedding

model = SparseTextEmbedding(model_name="Qdrant/bm25")

texts = [
    "termination",
    "Termination",
    "termination termination termination",
    "for",
    "terminate",
    "termination for convenience",
    "90 days",
    "180 days",
]

for text in texts:

    embedding = next(model.embed([text]))

    print("\nText:", text)
    print("Indices:", embedding.indices)
    print("Values:", embedding.values)
    print("Dimensions:", len(embedding.indices))
