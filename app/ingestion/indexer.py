from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from app.config import settings


def index_documents(chunks):
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model, api_key=settings.openai_api_key
    )

    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=settings.qdrant_url,
        collection_name=settings.qdrant_advanced_collection,
    )

    return vector_store
