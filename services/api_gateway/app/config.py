
import os
from pathlib import Path

from dotenv import load_dotenv


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[3]

# Load environment variables from project root
load_dotenv(BASE_DIR / ".env")


class Settings:

    APP_NAME: str = os.getenv(
        "APP_NAME",
        "RAGOps API Gateway"
    )

    APP_ENV: str = os.getenv(
        "APP_ENV",
        "development"
    )

    API_HOST: str = os.getenv(
        "API_HOST",
        "127.0.0.1"
    )

    API_PORT: int = int(
        os.getenv("API_PORT", "8000")
    )

    LOG_LEVEL: str = os.getenv(
        "LOG_LEVEL",
        "INFO"
    )

    REQUEST_TIMEOUT_SECONDS: float = float(
        os.getenv("REQUEST_TIMEOUT_SECONDS", "30")
    )

    GENERATION_SERVICE_URL: str = os.getenv(
        "GENERATION_SERVICE_URL",
        "http://127.0.0.1:8004"
    )


settings = Settings()
