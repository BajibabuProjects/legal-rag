from fastapi import APIRouter
from pydantic import BaseModel, Field
from baseline.generator import generate_answer
from time import perf_counter

router = APIRouter(prefix="/api/v1", tags=["RAG"])


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AnswerResponse(BaseModel):
    question: str
    answer: str
    latency_ms: float
    pipeline: str


@router.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    start = perf_counter()
    answer = generate_answer(request.question)
    latency = (perf_counter() - start) * 1000

    return AnswerResponse(
        question=request.question,
        answer=answer,
        latency_ms=latency,
        pipeline="baseline",
    )
