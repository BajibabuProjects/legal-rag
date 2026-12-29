import json
from pathlib import Path

from app.core.observability import langfuse_client

RESULTS_FILE = Path(__file__).parent / "generation_results.json"


def publish_scores():

    if langfuse_client is None:
        raise RuntimeError("Langfuse is not enabled")

    with open(RESULTS_FILE) as file:
        data = json.load(file)

    summary = data["summary"]

    metrics = {
        "faithfulness": summary["average_faithfulness"],
        "factual_correctness": summary["average_correctness"],
        "answer_relevancy": summary["average_relevance"],
        "answerability_accuracy": summary["answerability_accuracy"],
        "fallback_recall": summary["fallback_recall"],
        "false_rejection_rate": summary["false_rejection_rate"],
        "false_answer_rate": summary["false_answer_rate"],
    }

    with langfuse_client.start_as_current_observation(
        name="legal-rag-offline-evaluation", as_type="span"
    ) as span:

        span.update(
            metadata={
                "dataset_version": "v2",
                "total_queries": summary["total_queries"],
                "rerank_threshold": -5.5,
                "evaluation_type": "offline",
            }
        )

        for name, value in metrics.items():

            if value is None:
                continue

            span.score_trace(name=name, value=float(value), data_type="NUMERIC")

            print(f"Published: {name} = {value}")

    langfuse_client.flush()

    print("Evaluation scores published successfully")


if __name__ == "__main__":
    publish_scores()
