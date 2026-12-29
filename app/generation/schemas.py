from pydantic import BaseModel, Field


class GeneratedAnswer(BaseModel):

    answer: str = Field(description="Answer supported by the provided context")

    citation_ids: list[str] = Field(description="Source IDs supporting the answer")

    is_answerable: bool = Field(description="Whether the context supports the answer")
