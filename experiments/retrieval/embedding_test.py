import math

from langchain_openai import OpenAIEmbeddings
from app.config import settings


def cosine_similarity(a, b):

    dot_product = sum(x * y for x, y in zip(a, b))

    magnitude_a = math.sqrt(sum(x * x for x in a))
    magnitude_b = math.sqrt(sum(y * y for y in b))

    return dot_product / (magnitude_a * magnitude_b)


embeddings = OpenAIEmbeddings(
    model=settings.embedding_model, api_key=settings.openai_api_key
)

text = "Either party may terminate the agreement."
vector = embeddings.embed_query(text)

print("Original text:", text)
print("Vector dimensions:", len(vector))
print("First 10 values:", vector[:10])

sentences = [
    "How can I terminate the contract?",
    "How can I cancel the agreement?",
    "What are the payment terms?",
]

vectors = embeddings.embed_documents(sentences)

print("Termination vs Cancellation:", cosine_similarity(vectors[0], vectors[1]))

print("Termination vs Payment:", cosine_similarity(vectors[0], vectors[2]))
