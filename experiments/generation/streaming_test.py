from time import perf_counter

from langchain_openai import ChatOpenAI

from app.config import settings

llm = ChatOpenAI(
    model=settings.openai_model, api_key=settings.openai_api_key, temperature=0
)


def test_streaming():

    start = perf_counter()

    first_token_ms = None
    full_answer = ""

    for chunk in llm.stream("Explain retrieval augmented generation in 100 words."):

        content = chunk.content

        if not content:
            continue

        if first_token_ms is None:

            first_token_ms = (perf_counter() - start) * 1000

        print(content, end="", flush=True)

        full_answer += content

    total_ms = (perf_counter() - start) * 1000

    print("\n\n--- Streaming Metrics ---")

    if first_token_ms is not None:
        print(f"Time to first token: " f"{first_token_ms:.2f} ms")

    print(f"Total generation time: {total_ms:.2f} ms")

    print(f"Answer length: {len(full_answer)} characters")


if __name__ == "__main__":
    test_streaming()
