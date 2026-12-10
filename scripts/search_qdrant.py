
import os
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333"
)

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "insurance_policy_chunks"
)

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5"
)

TOP_K = 5


# --------------------------------------------------
# LOAD MODEL AND CONNECT
# --------------------------------------------------

def initialize():

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Connecting to Qdrant...")

    client = QdrantClient(url=QDRANT_URL)

    if not client.collection_exists(COLLECTION_NAME):
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' does not exist."
        )

    return model, client


# --------------------------------------------------
# SEARCH
# --------------------------------------------------

def search_policy(question, model, client):

    # BGE retrieval instruction for search queries.
    query_text = (
        "Represent this sentence for searching relevant passages: "
        + question
    )

    query_vector = model.encode(
        query_text,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=TOP_K,
        with_payload=True
    )

    print("\n====================================")
    print("SEARCH QUESTION")
    print("====================================")
    print(question)

    print("\n========== RETRIEVED RESULTS ==========")

    for rank, point in enumerate(results.points, start=1):

        payload = point.payload or {}

        print(f"\nResult #{rank}")
        print("Similarity score:", round(point.score, 4))
        print("Document:", payload.get("source_filename"))
        print("Page:", payload.get("page_number"))
        print("Extraction:", payload.get("extraction_method"))
        print("Content:")
        print(payload.get("content", "No content found."))
        print("-" * 60)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    model, client = initialize()

    question = input(
        "\nEnter your insurance-related question: "
    ).strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    search_policy(question, model, client)


if __name__ == "__main__":
    main()
