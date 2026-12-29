from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from qdrant_client import QdrantClient
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.api.qa import router as qa_router
from app.api.streaming import router as streaming_router
from app.api.advanced_qa import router as advanced_qa_router

from app.core.exception_handlers import register_exception_handlers
from app.core.observability import shutdown_observability


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.qdrant_client = QdrantClient(url=settings.qdrant_url, timeout=3)

    try:
        yield
    finally:
        app.state.qdrant_client.close()
        await run_in_threadpool(shutdown_observability)


app = FastAPI(
    title="LegalRAG",
    description="Legal Contract Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(qa_router)
app.include_router(streaming_router)
app.include_router(advanced_qa_router)

register_exception_handlers(app)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/health/qdrant")
def qdrant_health(request: Request):

    client = request.app.state.qdrant_client

    collections = client.get_collections()

    return {
        "status": "connected",
        "collections": [collection.name for collection in collections.collections],
    }
