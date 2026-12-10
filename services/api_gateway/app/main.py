
import logging
import time
import uuid

import httpx
from fastapi import FastAPI, HTTPException, Request

from services.api_gateway.app.config import settings
from services.api_gateway.app.schemas import (
    ChatRequest,
    ChatResponse,
    SourceReference,
)


# --------------------------------------------------
# LOGGING CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=settings.LOG_LEVEL.upper(),
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )
)

logger = logging.getLogger("ragops.api_gateway")


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "API Gateway for the RAGOps Insurance "
        "Policy Assistant."
    ),
    version="1.0.0"
)


# --------------------------------------------------
# REQUEST TRACKING MIDDLEWARE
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

    try:
        response = await call_next(request)

    except Exception:
        logger.exception(
            "Unhandled request error | request_id=%s | path=%s",
            request_id,
            request.url.path
        )
        raise

    latency_ms = (
        time.perf_counter() - start_time
    ) * 1000

    response.headers["X-Request-ID"] = request_id

    logger.info(
        "Request completed | request_id=%s | method=%s "
        "| path=%s | status=%s | latency_ms=%.2f",
        request_id,
        request.method,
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
        "application": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "status": "running",
        "service": "api_gateway"
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
async def health_check():

    return {
        "service": "api_gateway",
        "status": "healthy"
    }


# --------------------------------------------------
# CHAT ENDPOINT
# --------------------------------------------------

@app.post(
    "/api/v1/chat",
    response_model=ChatResponse
)
async def chat(
    chat_request: ChatRequest,
    request: Request
):

    request_id = request.state.request_id

    start_time = time.perf_counter()

    logger.info(
        "Chat request received | request_id=%s",
        request_id
    )

    # Prepare request for Generation Service.
    # Gateway uses "question"; Generation uses "query".

    generation_payload = {
        "query": chat_request.question,
        "top_k": chat_request.top_k
    }

    generation_url = (
        f"{settings.GENERATION_SERVICE_URL}"
        "/api/v1/generate"
    )

    try:

        async with httpx.AsyncClient(
            timeout=settings.REQUEST_TIMEOUT_SECONDS
        ) as client:

            generation_response = await client.post(
                generation_url,
                json=generation_payload,
                headers={
                    "X-Request-ID": request_id
                }
            )

            generation_response.raise_for_status()

            generation_data = generation_response.json()

    except httpx.TimeoutException:

        logger.error(
            "Generation Service timeout | request_id=%s",
            request_id
        )

        raise HTTPException(
            status_code=504,
            detail="Generation Service request timed out."
        )

    except httpx.HTTPStatusError as exc:

        logger.error(
            "Generation Service returned HTTP %s | request_id=%s",
            exc.response.status_code,
            request_id
        )

        raise HTTPException(
            status_code=502,
            detail="Generation Service returned an error."
        )

    except httpx.RequestError:

        logger.exception(
            "Unable to connect to Generation Service | request_id=%s",
            request_id
        )

        raise HTTPException(
            status_code=503,
            detail="Generation Service is unavailable."
        )

    except ValueError:

        logger.exception(
            "Invalid JSON from Generation Service | request_id=%s",
            request_id
        )

        raise HTTPException(
            status_code=502,
            detail="Generation Service returned an invalid response."
        )

    # Convert Generation Service sources into
    # the Gateway's public response schema.

    sources = [
        SourceReference(
            document=source.get(
                "source_filename",
                "Unknown document"
            ),
            page=source.get("page_number"),
            score=source.get("score")
        )
        for source in generation_data.get("sources", [])
    ]

    latency_ms = (
        time.perf_counter() - start_time
    ) * 1000

    logger.info(
        "Chat request completed | request_id=%s | latency_ms=%.2f",
        request_id,
        latency_ms
    )

    return ChatResponse(
        request_id=request_id,
        answer=generation_data.get("answer", ""),
        sources=sources,
        latency_ms=latency_ms
    )
