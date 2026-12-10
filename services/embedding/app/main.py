
import logging
import time
import uuid

import numpy as np

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from sentence_transformers import SentenceTransformer

from services.embedding.app.config import settings
from services.embedding.app.schemas import (
    EmbeddingRequest,
    EmbeddingResponse
)


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=settings.LOG_LEVEL.upper(),
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )
)

logger = logging.getLogger(
    "ragops.embedding"
)


# --------------------------------------------------
# MODEL INSTANCE
# --------------------------------------------------

embedding_model = None


# --------------------------------------------------
# APPLICATION LIFESPAN
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    global embedding_model

    logger.info(
        "Loading embedding model: %s",
        settings.MODEL_NAME
    )

    try:

        embedding_model = SentenceTransformer(
            settings.MODEL_NAME
        )

        # Verify model dimension
        actual_dimension = (
            embedding_model.get_sentence_embedding_dimension()
        )

        if actual_dimension != settings.VECTOR_DIMENSION:

            raise ValueError(
                f"Expected dimension "
                f"{settings.VECTOR_DIMENSION}, "
                f"received {actual_dimension}."
            )

        logger.info(
            "Embedding model loaded successfully. "
            "Dimension=%s",
            actual_dimension
        )

    except Exception:

        logger.exception(
            "Failed to initialize embedding model."
        )

        raise

    yield

    embedding_model = None

    logger.info(
        "Embedding service shutting down."
    )


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "Independent semantic embedding service "
        "using BGE-small."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# REQUEST TRACKING
# --------------------------------------------------

@app.middleware("http")
async def request_tracking_middleware(
    request: Request,
    call_next
):

    request_id = request.headers.get(
        "X-Request-ID",
        str(uuid.uuid4())
    )

    request.state.request_id = request_id

    start_time = time.perf_counter()

    response = await call_next(request)

    latency_ms = (
        time.perf_counter() - start_time
    ) * 1000

    response.headers["X-Request-ID"] = request_id

    logger.info(
        "Request completed | request_id=%s "
        "| path=%s | status=%s | latency_ms=%.2f",
        request_id,
        request.url.path,
        response.status_code,
        latency_ms
    )

    return response


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
async def root():

    return {
        "service": "embedding",
        "application": settings.APP_NAME,
        "status": "running",
        "model": settings.MODEL_NAME,
        "dimension": settings.VECTOR_DIMENSION
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
async def health_check():

    if embedding_model is None:

        raise HTTPException(
            status_code=503,
            detail="Embedding model is not initialized."
        )

    return {
        "service": "embedding",
        "status": "healthy",
        "model": settings.MODEL_NAME,
        "dimension": settings.VECTOR_DIMENSION
    }


# --------------------------------------------------
# CREATE EMBEDDINGS
# --------------------------------------------------

@app.post(
    "/api/v1/embeddings",
    response_model=EmbeddingResponse
)
def create_embeddings(
    request: EmbeddingRequest
):

    if embedding_model is None:

        raise HTTPException(
            status_code=503,
            detail="Embedding model is unavailable."
        )

    start_time = time.perf_counter()

    try:

        texts = request.texts

        # BGE query instruction
        if request.input_type == "query":

            instruction = (
                "Represent this sentence for searching "
                "relevant passages: "
            )

            texts = [
                instruction + text
                for text in texts
            ]

        logger.info(
            "Embedding request received | count=%s "
            "| input_type=%s",
            len(texts),
            request.input_type
        )

        # Generate embeddings
        embeddings = embedding_model.encode(
            texts,
            batch_size=settings.BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        # Validate dimensions
        if embeddings.shape[1] != settings.VECTOR_DIMENSION:

            raise ValueError(
                "Unexpected embedding dimension."
            )

        # Validate numeric values
        if not np.isfinite(embeddings).all():

            raise ValueError(
                "Embedding contains invalid numeric values."
            )

        # Calculate processing time
        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(
            "Embeddings generated successfully | "
            "count=%s | latency_ms=%.2f",
            len(embeddings),
            latency_ms
        )

        return EmbeddingResponse(
            status="success",
            model=settings.MODEL_NAME,
            dimension=settings.VECTOR_DIMENSION,
            total_embeddings=len(embeddings),
            embeddings=embeddings.tolist(),
            latency_ms=round(latency_ms, 2)
        )

    except Exception:

        logger.exception(
            "Embedding generation failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Embedding generation failed."
        )
