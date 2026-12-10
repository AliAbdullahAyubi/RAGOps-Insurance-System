
import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[3]

load_dotenv(BASE_DIR / ".env")


class Settings:

    APP_NAME = os.getenv(
        "EMBEDDING_APP_NAME",
        "RAGOps Embedding Service"
    )

    HOST = os.getenv(
        "EMBEDDING_HOST",
        "127.0.0.1"
    )

    PORT = int(
        os.getenv("EMBEDDING_PORT", "8002")
    )

    LOG_LEVEL = os.getenv(
        "LOG_LEVEL",
        "INFO"
    )

    MODEL_NAME = os.getenv(
        "EMBEDDING_MODEL",
        "BAAI/bge-small-en-v1.5"
    )

    VECTOR_DIMENSION = int(
        os.getenv("EMBEDDING_DIMENSION", "384")
    )

    BATCH_SIZE = int(
        os.getenv("EMBEDDING_BATCH_SIZE", "32")
    )

    MAX_TEXTS_PER_REQUEST = int(
        os.getenv("MAX_TEXTS_PER_REQUEST", "64")
    )

    MAX_TEXT_LENGTH = int(
        os.getenv("MAX_EMBEDDING_TEXT_LENGTH", "10000")
    )


settings = Settings()
