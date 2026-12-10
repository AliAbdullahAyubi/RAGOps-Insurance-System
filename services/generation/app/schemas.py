
from typing import Optional

from pydantic import BaseModel, Field


class GenerationRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=2000
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20
    )


class SourceReference(BaseModel):
    source_filename: Optional[str] = None
    page_number: Optional[int] = None
    score: Optional[float] = None


class GenerationResponse(BaseModel):
    status: str
    query: str
    answer: str
    provider: str
    model: str
    sources: list[SourceReference]
    latency_ms: float
