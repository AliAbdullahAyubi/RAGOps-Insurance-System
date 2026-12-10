
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[3]
load_dotenv(BASE_DIR / ".env")


class Settings:
    APP_NAME = os.getenv(
        "GENERATION_APP_NAME",
        "RAGOps Generation Service"
    )

    HOST = os.getenv("GENERATION_HOST", "127.0.0.1")
    PORT = int(os.getenv("GENERATION_PORT", "8004"))

    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    # Provider: mock or groq
    GENERATION_PROVIDER = os.getenv(
        "GENERATION_PROVIDER",
        "mock"
    ).lower()

    # Retrieval Service
    RETRIEVAL_SERVICE_URL = os.getenv(
        "RETRIEVAL_SERVICE_URL",
        "http://127.0.0.1:8003"
    )

    RETRIEVAL_TIMEOUT_SECONDS = float(
        os.getenv("RETRIEVAL_TIMEOUT_SECONDS", "60")
    )

    # Groq configuration
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

    GROQ_MODEL = os.getenv(
        "GROQ_MODEL",
        "llama-3.3-70b-versatile"
    )

    GROQ_TEMPERATURE = float(
        os.getenv("GROQ_TEMPERATURE", "0.2")
    )

    GROQ_MAX_TOKENS = int(
        os.getenv("GROQ_MAX_TOKENS", "800")
    )

    MAX_CONTEXT_CHARS = int(
        os.getenv("MAX_CONTEXT_CHARS", "18000")
    )


settings = Settings()
