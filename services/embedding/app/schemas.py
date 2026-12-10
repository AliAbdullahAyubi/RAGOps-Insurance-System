
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator
)


class EmbeddingRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Text passages to convert into vectors"
    )

    input_type: Literal["passage", "query"] = Field(
        default="passage",
        description="Whether input represents a document or search query"
    )

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, texts):

        for text in texts:

            if not text.strip():
                raise ValueError(
                    "Text cannot be empty."
                )

            if len(text) > 10000:
                raise ValueError(
                    "Text exceeds the maximum length of 10000 characters."
                )

        return texts


class EmbeddingResponse(BaseModel):

    status: str

    model: str

    dimension: int

    total_embeddings: int

    embeddings: list[list[float]]

    latency_ms: float
