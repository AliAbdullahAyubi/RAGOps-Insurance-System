
import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[3]

load_dotenv(BASE_DIR / ".env")


class Settings:

    APP_NAME = os.getenv(
        "RETRIEVAL_APP_NAME",
        "RAGOps Retrieval Service"
    )

    HOST = os.getenv(
        "RETRIEVAL_HOST",
        "127.0.0.1"
    )

    PORT = int(
        os.getenv("RETRIEVAL_PORT", "8003")
    )

    LOG_LEVEL = os.getenv(
        "LOG_LEVEL",
        "INFO"
    )

    # Qdrant configuration
    QDRANT_URL = os.getenv(
        "QDRANT_URL",
        "http://localhost:6333"
    )

    QDRANT_API_KEY = os.getenv(
        "QDRANT_API_KEY",
        None
    )

    QDRANT_COLLECTION_NAME = os.getenv(
        "QDRANT_COLLECTION_NAME",
        "insurance_policy_chunks"
    )

    VECTOR_DIMENSION = int(
        os.getenv("EMBEDDING_DIMENSION", "384")
    )

    # Embedding service
    EMBEDDING_SERVICE_URL = os.getenv(
        "EMBEDDING_SERVICE_URL",
        "http://127.0.0.1:8002"
    )

    EMBEDDING_TIMEOUT_SECONDS = float(
        os.getenv("EMBEDDING_TIMEOUT_SECONDS", "30")
    )

    # Retrieval configuration
    DEFAULT_TOP_K = int(
        os.getenv("RETRIEVAL_TOP_K", "5")
    )

    MAX_TOP_K = int(
        os.getenv("RETRIEVAL_MAX_TOP_K", "20")
    )

    # Qdrant payload field containing text
    PAYLOAD_TEXT_KEY = os.getenv(
        "QDRANT_TEXT_KEY",
        "text"
    )


settings = Settings()
