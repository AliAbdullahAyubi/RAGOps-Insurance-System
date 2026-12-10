
import logging
import time

import httpx

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException

from groq import Groq

from services.generation.app.config import settings
from services.generation.app.schemas import (
    GenerationRequest,
    GenerationResponse,
    SourceReference
)

from services.generation.app.providers import (
    generate_with_mock,
    generate_with_groq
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

logger = logging.getLogger("ragops.generation")


# --------------------------------------------------
# GLOBAL CLIENTS
# --------------------------------------------------

retrieval_http_client = None
groq_client = None


# --------------------------------------------------
# APPLICATION LIFESPAN
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    global retrieval_http_client
    global groq_client

    logger.info("Initializing Generation Service...")

    if settings.GENERATION_PROVIDER not in ("mock", "groq"):
        raise RuntimeError(
            "GENERATION_PROVIDER must be 'mock' or 'groq'."
        )

    retrieval_http_client = httpx.Client(
        base_url=settings.RETRIEVAL_SERVICE_URL,
        timeout=settings.RETRIEVAL_TIMEOUT_SECONDS
    )

    if settings.GENERATION_PROVIDER == "groq":

        if not settings.GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is missing from environment."
            )

        groq_client = Groq(
            api_key=settings.GROQ_API_KEY
        )

    logger.info(
        "Generation Service initialized | provider=%s",
        settings.GENERATION_PROVIDER
    )

    yield

    if retrieval_http_client is not None:
        retrieval_http_client.close()

    logger.info("Generation Service shut down.")


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "LLM-based answer generation using retrieved "
        "insurance policy context."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# ROOT
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "service": "generation",
        "status": "running",
        "provider": settings.GENERATION_PROVIDER
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    if retrieval_http_client is None:
        raise HTTPException(
            status_code=503,
            detail="Retrieval client is unavailable."
        )

    try:

        response = retrieval_http_client.get("/health")
        response.raise_for_status()

        return {
            "service": "generation",
            "status": "healthy",
            "retrieval_service": "connected",
            "provider": settings.GENERATION_PROVIDER,
            "model": (
                settings.GROQ_MODEL
                if settings.GENERATION_PROVIDER == "groq"
                else "mock-extractive"
            )
        }

    except httpx.HTTPError:

        logger.exception(
            "Generation health check failed."
        )

        raise HTTPException(
            status_code=503,
            detail="Retrieval dependency is unavailable."
        )


# --------------------------------------------------
# GENERATION ENDPOINT
# --------------------------------------------------

@app.post(
    "/api/v1/generate",
    response_model=GenerationResponse
)
def generate(request: GenerationRequest):

    if retrieval_http_client is None:
        raise HTTPException(
            status_code=503,
            detail="Generation Service is not initialized."
        )

    start_time = time.perf_counter()

    try:

        logger.info(
            "Generation started | query_length=%s | top_k=%s",
            len(request.query),
            request.top_k
        )

        # ------------------------------------------
        # STEP 1: CALL RETRIEVAL SERVICE
        # ------------------------------------------

        retrieval_response = retrieval_http_client.post(
            "/api/v1/retrieve",
            json={
                "query": request.query,
                "top_k": request.top_k
            }
        )

        retrieval_response.raise_for_status()

        retrieval_data = retrieval_response.json()

        passages = retrieval_data.get("results", [])

        # ------------------------------------------
        # STEP 2: PREPARE SOURCE REFERENCES
        # ------------------------------------------

        sources = [
            SourceReference(
                source_filename=item.get("source_filename"),
                page_number=item.get("page_number"),
                score=item.get("score")
            )
            for item in passages
        ]

        # ------------------------------------------
        # STEP 3: GENERATE ANSWER
        # ------------------------------------------

        if not passages:

            answer = (
                "I could not find relevant information "
                "in the available insurance policy documents."
            )

            model = (
                "mock-extractive"
                if settings.GENERATION_PROVIDER == "mock"
                else settings.GROQ_MODEL
            )

        elif settings.GENERATION_PROVIDER == "mock":

            answer, model = generate_with_mock(
                request.query,
                passages
            )

        else:

            answer, model = generate_with_groq(
                request.query,
                passages,
                groq_client
            )

        # ------------------------------------------
        # STEP 4: CALCULATE LATENCY
        # ------------------------------------------

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(
            "Generation completed | provider=%s "
            "| sources=%s | latency_ms=%.2f",
            settings.GENERATION_PROVIDER,
            len(sources),
            latency_ms
        )

        return GenerationResponse(
            status="success",
            query=request.query,
            answer=answer,
            provider=settings.GENERATION_PROVIDER,
            model=model,
            sources=sources,
            latency_ms=round(latency_ms, 2)
        )

    except httpx.HTTPError:

        logger.exception(
            "Retrieval Service communication failed."
        )

        raise HTTPException(
            status_code=502,
            detail="Unable to communicate with Retrieval Service."
        )

    except Exception:

        logger.exception(
            "Answer generation failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Answer generation failed."
        )
