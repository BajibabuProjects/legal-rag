import asyncio
import json
import logging
from time import perf_counter
from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.api.advanced_qa import QuestionRequest
from app.generation.cached_generator import generate_answer

router = APIRouter(prefix="/api/v1", tags=["Streaming"])

logger = logging.getLogger(__name__)


def format_event(event: str, data: dict):

    payload = json.dumps(data, ensure_ascii=False)

    return f"event: {event}\ndata: {payload}\n\n"


@router.post("/ask/stream")
async def ask_stream(request: QuestionRequest):

    async def event_generator():

        start = perf_counter()

        try:

            yield format_event(
                "status", {"stage": "started", "message": "Processing your question"}
            )

            yield format_event(
                "status",
                {"stage": "processing", "message": "Searching and generating answer"},
            )

            response = await run_in_threadpool(generate_answer, request.question)

            latency_ms = (perf_counter() - start) * 1000

            yield format_event(
                "answer", {**response, "latency_ms": round(latency_ms, 2)}
            )

            yield format_event("done", {"success": True})

        except Exception:

            logger.exception("RAG streaming failed")

            yield format_event("error", {"message": "Unable to process the question"})

            yield format_event("done", {"success": False})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/stream-test")
async def stream_test():

    async def event_generator():

        words = ["The", "termination", "notice", "period", "is", "90", "days."]

        for word in words:
            payload = json.dumps({"token": word + " "})

            yield f"event: token\ndata: {payload}\n\n"
            await asyncio.sleep(0.5)
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
