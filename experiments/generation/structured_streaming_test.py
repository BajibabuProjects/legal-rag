from time import perf_counter

from langchain_openai import ChatOpenAI

from app.config import settings
from app.generation.schemas import GeneratedAnswer

llm = ChatOpenAI(
    model=settings.openai_model, api_key=settings.openai_api_key, temperature=0
)

structured_llm = llm.with_structured_output(GeneratedAnswer)


def test_structured_streaming():

    prompt = """
    Answer the question using only the context.

    Context:
    Source ID: S1

    Either party may terminate this agreement
    by providing 90 days' prior written notice.

    Question:
    What is the termination notice period?

    Return the answer, citation IDs and
    whether the question is answerable.
    """

    start = perf_counter()

    first_chunk_ms = None
    final_response = None
    chunk_count = 0

    for chunk in structured_llm.stream(prompt):

        if chunk is None:
            continue

        chunk_count += 1

        elapsed = (perf_counter() - start) * 1000

        if first_chunk_ms is None:
            first_chunk_ms = elapsed

        print(f"\n--- Chunk {chunk_count} ---")
        print(f"Elapsed: {elapsed:.2f} ms")
        print("Type:", type(chunk).__name__)
        print("Content:", chunk)

        final_response = chunk

    total_ms = (perf_counter() - start) * 1000

    print("\n--- Structured Streaming Metrics ---")
    print("Total chunks:", chunk_count)

    if first_chunk_ms is not None:
        print(f"First structured chunk: {first_chunk_ms:.2f} ms")

    print(f"Total latency: {total_ms:.2f} ms")

    print("\nFinal response:")
    print(final_response)


if __name__ == "__main__":
    test_structured_streaming()
