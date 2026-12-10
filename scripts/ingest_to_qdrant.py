
import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

INPUT_FILE = BASE_DIR / "data" / "processed" / "embedded_chunks.jsonl"

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333"
)

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "insurance_policy_chunks"
)

VECTOR_SIZE = int(os.getenv("EMBEDDING_DIMENSION", "384"))

BATCH_SIZE = 64

# Fixed namespace makes UUID generation reproducible.
POINT_NAMESPACE = uuid.UUID(
    "a2a9c45e-7f4e-4f0c-9e9b-7f82a7a4c101"
)


# --------------------------------------------------
# LOAD EMBEDDED CHUNKS
# --------------------------------------------------

def load_embedded_chunks():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Embedded chunks not found: {INPUT_FILE}"
        )

    chunks = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                )

            if len(record.get("embedding", [])) != VECTOR_SIZE:
                raise ValueError(
                    f"Invalid vector dimension on line {line_number}"
                )

            if not record.get("content", "").strip():
                raise ValueError(
                    f"Empty content on line {line_number}"
                )

            chunks.append(record)

    if not chunks:
        raise ValueError("No embedded chunks found.")

    print("Loaded embedded chunks:", len(chunks))

    return chunks


# --------------------------------------------------
# CONNECT TO QDRANT
# --------------------------------------------------

def connect_qdrant():

    print("\nConnecting to Qdrant:", QDRANT_URL)

    client = QdrantClient(url=QDRANT_URL)

    if not client.collection_exists(COLLECTION_NAME):
        print("Qdrant connection successful.")
    else:
        print("Qdrant connection successful.")

    return client


# --------------------------------------------------
# CREATE OR VALIDATE COLLECTION
# --------------------------------------------------

def setup_collection(client):

    if client.collection_exists(COLLECTION_NAME):

        print(
            f"\nCollection '{COLLECTION_NAME}' already exists."
        )

        collection_info = client.get_collection(
            COLLECTION_NAME
        )

        vector_config = collection_info.config.params.vectors

        if not isinstance(vector_config, models.VectorParams):
            raise ValueError(
                "Collection uses an unexpected named-vector configuration."
            )

        if vector_config.size != VECTOR_SIZE:
            raise ValueError(
                f"Collection dimension is {vector_config.size}, "
                f"expected {VECTOR_SIZE}."
            )

        if vector_config.distance != models.Distance.COSINE:
            raise ValueError(
                "Collection distance must be COSINE."
            )

        print("Existing collection configuration verified.")

    else:

        print("\nCreating Qdrant collection...")

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        print("Collection created successfully.")


# --------------------------------------------------
# GENERATE DETERMINISTIC POINT ID
# --------------------------------------------------

def create_point_id(chunk_id):

    return str(
        uuid.uuid5(POINT_NAMESPACE, chunk_id)
    )


# --------------------------------------------------
# UPLOAD POINTS
# --------------------------------------------------

def upload_chunks(client, chunks):

    total = len(chunks)

    print("\nUploading points to Qdrant...")

    for start in range(0, total, BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        points = []

        for chunk in batch:

            point_id = create_point_id(
                chunk["chunk_id"]
            )

            payload = {
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "source_filename": chunk["source_filename"],
                "page_number": chunk["page_number"],
                "extraction_method": chunk["extraction_method"],
                "chunk_index": chunk["chunk_index"],
                "content": chunk["content"],
                "character_count": chunk["character_count"],
                "content_hash": chunk["content_hash"],
                "embedding_model": chunk["embedding_model"]
            }

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=chunk["embedding"],
                    payload=payload
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        uploaded = min(start + len(batch), total)

        print(f"Uploaded {uploaded}/{total} points.")

    print("\nAll points uploaded successfully.")


# --------------------------------------------------
# VERIFY DATABASE
# --------------------------------------------------

def verify_collection(client, expected_count):

    info = client.get_collection(COLLECTION_NAME)

    print("\n========== QDRANT VERIFICATION ==========")
    print("Collection:", COLLECTION_NAME)
    print("Stored points:", info.points_count)
    print("Expected points:", expected_count)
    print("Vector size:", info.config.params.vectors.size)
    print("Distance:", info.config.params.vectors.distance)

    if info.points_count != expected_count:
        raise RuntimeError(
            "Stored point count does not match expected count."
        )

    print("\nQdrant ingestion verification passed!")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("====================================")
    print("RAGOPS QDRANT INGESTION")
    print("====================================")

    chunks = load_embedded_chunks()

    client = connect_qdrant()

    setup_collection(client)

    upload_chunks(client, chunks)

    verify_collection(client, len(chunks))

    print("\n====================================")
    print("QDRANT INGESTION COMPLETED")
    print("====================================")


if __name__ == "__main__":
    main()
