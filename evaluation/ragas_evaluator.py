import asyncio
import json

from pathlib import Path
from statistics import mean, median, quantiles

from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory

from ragas.metrics.collections import Faithfulness, FactualCorrectness, AnswerRelevancy

from app.config import settings

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "generation_dataset.json"
OUTPUT_PATH = BASE_DIR / "generation_results.json"


# 1. Initialize OpenAI client

client = AsyncOpenAI(api_key=settings.openai_api_key)


# 2. Initialize judge LLM

judge_llm = llm_factory(settings.openai_model, client=client)

print("Judge LLM type:", type(judge_llm).__name__)


# 3. Initialize embedding model

embeddings = embedding_factory("openai", model=settings.embedding_model, client=client)


# 4. Initialize evaluation metrics

faithfulness_metric = Faithfulness(llm=judge_llm)

correctness_metric = FactualCorrectness(llm=judge_llm)

relevance_metric = AnswerRelevancy(llm=judge_llm, embeddings=embeddings)

print("All evaluation metrics initialized")


# 5. Evaluate a single record


async def evaluate_record(record):

    question = record["user_input"]
    answer = record["response"]
    reference = record["reference"]
    contexts = record["retrieved_contexts"]

    print("Evaluating faithfulness...")

    faithfulness = await faithfulness_metric.ascore(
        user_input=question, response=answer, retrieved_contexts=contexts
    )

    print("Evaluating correctness...")

    correctness = await correctness_metric.ascore(response=answer, reference=reference)

    print("Evaluating relevance...")

    relevance = await relevance_metric.ascore(user_input=question, response=answer)

    return {
        "faithfulness": float(faithfulness.value),
        "correctness": float(correctness.value),
        "relevance": float(relevance.value),
    }


# 6. Calculate aggregate metrics


def summarize_results(results):

    scored_results = [
        result for result in results if result["faithfulness"] is not None
    ]

    answerable = [result for result in results if result["expected_answerable"]]

    unanswerable = [result for result in results if not result["expected_answerable"]]

    correct_rejections = sum(
        not result["predicted_answerable"] for result in unanswerable
    )

    false_rejections = sum(not result["predicted_answerable"] for result in answerable)

    false_answers = sum(result["predicted_answerable"] for result in unanswerable)

    latencies = [result["latency_ms"] for result in results]

    return {
        "total_queries": len(results),
        "answerable_queries": len(answerable),
        "unanswerable_queries": len(unanswerable),
        "scored_queries": len(scored_results),
        "average_faithfulness": (
            mean(r["faithfulness"] for r in scored_results) if scored_results else None
        ),
        "average_correctness": (
            mean(r["correctness"] for r in scored_results) if scored_results else None
        ),
        "average_relevance": (
            mean(r["relevance"] for r in scored_results) if scored_results else None
        ),
        "answerability_accuracy": mean(r["answerability_correct"] for r in results),
        "fallback_recall": (
            correct_rejections / len(unanswerable) if unanswerable else None
        ),
        "false_rejection_rate": (
            false_rejections / len(answerable) if answerable else None
        ),
        "false_answer_rate": (
            false_answers / len(unanswerable) if unanswerable else None
        ),
        "average_latency_ms": mean(latencies),
        "p50_latency_ms": median(latencies),
        "p95_latency_ms": (
            quantiles(latencies, n=100, method="inclusive")[94]
            if len(latencies) > 1
            else latencies[0]
        ),
        "min_latency_ms": min(latencies),
        "max_latency_ms": max(latencies),
    }


# 7. Evaluate the complete dataset


async def evaluate_dataset():

    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    if not dataset:
        raise ValueError("Generation dataset is empty")

    results = []

    for index, record in enumerate(dataset, start=1):

        print(f"\n--- Evaluating {index}/{len(dataset)} ---")
        print(f"Question: {record['user_input']}")

        expected = record["expected_answerable"]
        predicted = record["predicted_answerable"]

        result = {
            "id": record["id"],
            "question": record["user_input"],
            "answer": record["response"],
            "reference": record["reference"],
            "citations": record["citations"],
            "expected_answerable": expected,
            "predicted_answerable": predicted,
            "answerability_correct": expected == predicted,
            "fallback_reason": record["fallback_reason"],
            "latency_ms": record["latency_ms"],
            "faithfulness": None,
            "correctness": None,
            "relevance": None,
        }

        # Evaluate generation quality for
        # answerable and successfully answered questions

        if expected and predicted:

            scores = await evaluate_record(record)

            result.update(scores)

        else:

            print("Skipping Ragas generation metrics")

        results.append(result)

        print(json.dumps(result, indent=4))

    summary = summarize_results(results)

    output = {"summary": summary, "results": results}

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\n--- Final Evaluation Summary ---")

    print(json.dumps(summary, indent=4))

    print(f"\nResults saved: {OUTPUT_PATH}")


# 8. Entry point

if __name__ == "__main__":

    asyncio.run(evaluate_dataset())
