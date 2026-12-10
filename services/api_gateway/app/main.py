
import logging
import time
import uuid

from fastapi import FastAPI, HTTPException, Request

from services.api_gateway.app.config import settings
from services.api_gateway.app.schemas import ChatRequest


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

@app.post("/api/v1/chat")
async def chat(request: ChatRequest):

    request_id = getattr(
        request,
        "request_id",
        "unknown"
    )

    logger.info(
        "Chat request received | request_id=%s",
        request_id
    )

    # Downstream microservices will be connected
    # in subsequent milestones.

    raise HTTPException(
        status_code=501,
        detail=(
            "RAG orchestration is not connected yet. "
            "The API Gateway endpoint is ready."
        )
    )
