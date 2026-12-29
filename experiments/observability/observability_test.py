from time import sleep

from app.core.observability import langfuse_client

if langfuse_client is None:
    raise RuntimeError("Langfuse is disabled")


with langfuse_client.start_as_current_observation(
    name="legal-rag-test", as_type="span"
) as root_span:

    root_span.update(input={"question": "What is RAG?"})

    with langfuse_client.start_as_current_observation(
        name="retrieval-test", as_type="span"
    ) as retrieval_span:

        sleep(0.2)

        retrieval_span.update(output={"retrieved_chunks": 3})

    root_span.update(output={"status": "success"})


langfuse_client.flush()

print("Trace submitted")
