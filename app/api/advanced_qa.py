from time import perf_counter

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.generation.cached_generator import generate_answer
from app.core.rate_limiter import check_rate_limit

router = APIRouter(prefix="/api/v1", tags=["Advanced RAG"])


class QuestionRequest(BaseModel):

    question: str = Field(min_length=1, max_length=2000)


@router.post("/ask/advanced", dependencies=[Depends(check_rate_limit)])
def ask_advanced(request: QuestionRequest):
    start = perf_counter()

    response = generate_answer(question=request.question)
    latency_ms = (perf_counter() - start) * 1000
    return {
        "question": request.question,
        **response,
        "latency_ms": round(latency_ms, 2),
        "pipeline": "advanced",
    }
