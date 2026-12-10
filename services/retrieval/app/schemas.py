
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class RetrievalRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=3,
        max_length=4000
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20
    )


class RetrievedPassage(BaseModel):

    text: str

    document_id: Optional[str] = None

    source_filename: Optional[str] = None

    page_number: Optional[int] = None

    extraction_method: Optional[str] = None

    score: float

    metadata: dict = Field(
        default_factory=dict
    )


class RetrievalResponse(BaseModel):

    status: str

    query: str

    collection: str

    total_results: int

    results: list[RetrievedPassage]

    latency_ms: float
