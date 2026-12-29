from app.retrieval.dense_retriever import retrieve_documents as dense_retrieve

from app.retrieval.hybrid_retriever import retrieve_documents as hybrid_retrieve

from app.retrieval.advanced_retriever import retrieve_documents as advanced_retrieve


def evaluate_dense(question, k=3):

    results = dense_retrieve(question, k=k)

    return [document.metadata["chunk_id"] for document, score in results]


def evaluate_hybrid(question, k=3):

    results = hybrid_retrieve(question, k=k)

    return [point.payload["metadata"]["chunk_id"] for point in results]


def evaluate_advanced(question, k=3):

    results = advanced_retrieve(question, k=k)

    return [result["metadata"]["chunk_id"] for result in results]


PIPELINES = {
    "dense": evaluate_dense,
    "hybrid": evaluate_hybrid,
    "advanced": evaluate_advanced,
}
