from time import perf_counter

from app.config import settings
from app.core.cache import cache

from app.generation.advanced_generator import (
    generate_answer as generate_uncached_answer,
)

from app.retrieval.advanced_retriever import retrieval_cache_key
from app.core.observability import trace


def answer_cache_key(question: str, include_context: bool = False):

    return cache.generate_key(
        "answer",
        retrieval_key=retrieval_cache_key(question),
        llm_model=settings.openai_model,
        prompt_version=settings.prompt_version,
        include_context=include_context,
    )


@trace(name="legal-rag-request")
def generate_answer(question: str, include_context: bool = False):

    start = perf_counter()

    key = answer_cache_key(question=question, include_context=include_context)

    cached_response = cache.get(key)

    if cached_response is not None:

        print("Answer cache: HIT")

        elapsed = (perf_counter() - start) * 1000

        print(f"Answer latency: {elapsed:.2f} ms")

        return cached_response

    print("Answer cache: MISS")

    response = generate_uncached_answer(
        question=question, include_context=include_context
    )

    if response["is_answerable"]:

        cache.set(key=key, value=response, ttl=settings.answer_cache_ttl)

    elif response.get("fallback_reason") == "no_relevant_chunks":

        cache.set(key=key, value=response, ttl=60)

    elapsed = (perf_counter() - start) * 1000

    print(f"Total answer latency: {elapsed:.2f} ms")

    return response
