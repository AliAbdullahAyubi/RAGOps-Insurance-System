
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        min_length=3,
        max_length=4000,
        description="Insurance-related user question"
    )

    conversation_id: Optional[str] = Field(
        default=None,
        description="Optional conversation identifier"
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of policy passages to retrieve"
    )


class SourceReference(BaseModel):

    document: str

    page: Optional[int] = None

    score: Optional[float] = None


class ChatResponse(BaseModel):

    request_id: str

    answer: str

    sources: list[SourceReference] = Field(
        default_factory=list
    )

    latency_ms: float
