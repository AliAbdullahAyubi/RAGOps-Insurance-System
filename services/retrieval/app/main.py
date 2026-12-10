
import logging
import time
import uuid

import httpx

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from qdrant_client import QdrantClient

from services.retrieval.app.config import settings
from services.retrieval.app.schemas import (
    RetrievalRequest,
    RetrievalResponse,
    RetrievedPassage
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
    "ragops.retrieval"
)


# --------------------------------------------------
# GLOBAL CLIENTS
# --------------------------------------------------

qdrant_client = None
embedding_http_client = None


# --------------------------------------------------
# APPLICATION LIFESPAN
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    global qdrant_client
    global embedding_http_client

    logger.info(
        "Initializing Retrieval Service..."
    )

    try:

        # Initialize Qdrant
        qdrant_client = QdrantClient(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY
        )

        # Verify collection exists
        collection_info = (
            qdrant_client.get_collection(
                collection_name=settings.QDRANT_COLLECTION_NAME
            )
        )

        logger.info(
            "Connected to Qdrant. Collection=%s",
            settings.QDRANT_COLLECTION_NAME
        )

        # Verify embedding dimension
        vectors_config = collection_info.config.params.vectors

        if isinstance(vectors_config, dict):

            vector_dimensions = {
                name: config.size
                for name, config in vectors_config.items()
            }

            if settings.VECTOR_DIMENSION not in vector_dimensions.values():

                raise ValueError(
                    "Qdrant collection vector dimension "
                    "does not match the configured dimension."
                )

        elif vectors_config.size != settings.VECTOR_DIMENSION:

            raise ValueError(
                "Qdrant vector dimension mismatch."
            )

        # Initialize HTTP client
        embedding_http_client = httpx.Client(
            base_url=settings.EMBEDDING_SERVICE_URL,
            timeout=settings.EMBEDDING_TIMEOUT_SECONDS
        )

        logger.info(
            "Retrieval Service initialized successfully."
        )

    except Exception:

        logger.exception(
            "Retrieval Service initialization failed."
        )

        if qdrant_client is not None:
            qdrant_client.close()

        raise

    yield

    # Shutdown
    if qdrant_client is not None:
        qdrant_client.close()

    if embedding_http_client is not None:
        embedding_http_client.close()

    logger.info(
        "Retrieval Service shut down."
    )


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "Semantic retrieval service using "
        "BGE embeddings and Qdrant."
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
# ROOT
# --------------------------------------------------

@app.get("/")
async def root():

    return {
        "service": "retrieval",
        "application": settings.APP_NAME,
        "status": "running",
        "collection": settings.QDRANT_COLLECTION_NAME
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    if qdrant_client is None:
        raise HTTPException(
            status_code=503,
            detail="Qdrant is unavailable."
        )

    if embedding_http_client is None:
        raise HTTPException(
            status_code=503,
            detail="Embedding client is unavailable."
        )

    try:

        qdrant_client.get_collection(
            collection_name=settings.QDRANT_COLLECTION_NAME
        )

        embedding_response = (
            embedding_http_client.get("/health")
        )

        embedding_response.raise_for_status()

        return {
            "service": "retrieval",
            "status": "healthy",
            "qdrant": "connected",
            "embedding_service": "connected",
            "collection": settings.QDRANT_COLLECTION_NAME
        }

    except Exception:

        logger.exception(
            "Retrieval health check failed."
        )

        raise HTTPException(
            status_code=503,
            detail="A retrieval dependency is unavailable."
        )


# --------------------------------------------------
# RETRIEVAL ENDPOINT
# --------------------------------------------------

@app.post(
    "/api/v1/retrieve",
    response_model=RetrievalResponse
)
def retrieve(
    request: RetrievalRequest
):

    if qdrant_client is None or embedding_http_client is None:

        raise HTTPException(
            status_code=503,
            detail="Retrieval service is not initialized."
        )

    start_time = time.perf_counter()

    try:

        logger.info(
            "Retrieval started | query_length=%s | top_k=%s",
            len(request.query),
            request.top_k
        )

        # ------------------------------------------
        # STEP 1: GENERATE QUERY EMBEDDING
        # ------------------------------------------

        embedding_response = (
            embedding_http_client.post(
                "/api/v1/embeddings",
                json={
                    "texts": [request.query],
                    "input_type": "query"
                }
            )
        )

        embedding_response.raise_for_status()

        embedding_data = embedding_response.json()

        query_vector = (
            embedding_data["embeddings"][0]
        )

        # ------------------------------------------
        # STEP 2: SEARCH QDRANT
        # ------------------------------------------

        search_results = qdrant_client.search(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            query_vector=query_vector,
            limit=request.top_k,
            with_payload=True
        )

        # ------------------------------------------
        # STEP 3: PROCESS RESULTS
        # ------------------------------------------

        passages = []

        for point in search_results:

            payload = point.payload or {}

            text = payload.get(
                settings.PAYLOAD_TEXT_KEY
            )

            # Fallback payload keys
            if text is None:

                for key in (
                    "chunk_text",
                    "content",
                    "page_content"
                ):

                    if payload.get(key) is not None:

                        text = payload[key]
                        break

            if not isinstance(text, str) or not text.strip():

                logger.warning(
                    "Skipping point with missing text payload. "
                    "point_id=%s",
                    point.id
                )

                continue

            # Remove passage text from metadata
            metadata = {
                key: value
                for key, value in payload.items()
                if key not in (
                    settings.PAYLOAD_TEXT_KEY,
                    "chunk_text",
                    "content",
                    "page_content"
                )
            }

            passages.append(
                RetrievedPassage(
                    text=text,
                    document_id=payload.get("document_id"),
                    source_filename=payload.get("source_filename"),
                    page_number=payload.get("page_number"),
                    extraction_method=payload.get("extraction_method"),
                    score=float(point.score),
                    metadata=metadata
                )
            )

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(
            "Retrieval completed | results=%s "
            "| latency_ms=%.2f",
            len(passages),
            latency_ms
        )

        return RetrievalResponse(
            status="success",
            query=request.query,
            collection=settings.QDRANT_COLLECTION_NAME,
            total_results=len(passages),
            results=passages,
            latency_ms=round(latency_ms, 2)
        )

    except httpx.HTTPError:

        logger.exception(
            "Embedding service communication failed."
        )

        raise HTTPException(
            status_code=502,
            detail="Unable to communicate with Embedding Service."
        )

    except Exception:

        logger.exception(
            "Retrieval operation failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Retrieval operation failed."
        )
