
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "document_chunks.jsonl"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "embedded_chunks.jsonl"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EXPECTED_DIMENSION = 384
BATCH_SIZE = 32


# --------------------------------------------------
# LOAD CHUNKS
# --------------------------------------------------

def load_chunks():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {INPUT_FILE}"
        )

    chunks = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                )

    if not chunks:
        raise ValueError("No chunks found.")

    print(f"Loaded {len(chunks)} chunks.")

    return chunks


# --------------------------------------------------
# LOAD EMBEDDING MODEL
# --------------------------------------------------

def load_model():

    print("\nLoading embedding model:", MODEL_NAME)

    model = SentenceTransformer(MODEL_NAME)

    dimension = model.get_sentence_embedding_dimension()

    print("Model loaded successfully.")
    print("Embedding dimension:", dimension)

    if dimension != EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected {EXPECTED_DIMENSION} dimensions, "
            f"but model returned {dimension}."
        )

    return model


# --------------------------------------------------
# GENERATE EMBEDDINGS
# --------------------------------------------------

def generate_embeddings(chunks, model):

    texts = [chunk["content"] for chunk in chunks]

    if any(not text.strip() for text in texts):
        raise ValueError("Empty chunk content detected.")

    print("\nGenerating embeddings...")
    print("Total texts:", len(texts))
    print("Batch size:", BATCH_SIZE)

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    if embeddings.shape != (
        len(chunks),
        EXPECTED_DIMENSION
    ):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embedding values detected.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("Embedding normalization failed.")

    print("\nEmbeddings generated successfully.")
    print("Embedding matrix shape:", embeddings.shape)

    return embeddings


# --------------------------------------------------
# SAVE EMBEDDINGS
# --------------------------------------------------

def save_embeddings(chunks, embeddings):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nSaving embedded chunks...")

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        for chunk, embedding in zip(chunks, embeddings):

            record = {
                **chunk,
                "embedding_model": MODEL_NAME,
                "embedding_dimension": EXPECTED_DIMENSION,
                "embedding": embedding.tolist()
            }

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print("Saved:", OUTPUT_FILE)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("====================================")
    print("RAGOPS EMBEDDING GENERATION")
    print("====================================")

    chunks = load_chunks()

    model = load_model()

    embeddings = generate_embeddings(chunks, model)

    save_embeddings(chunks, embeddings)

    print("\n====================================")
    print("EMBEDDING PIPELINE COMPLETED")
    print("====================================")
    print("Total chunks:", len(chunks))
    print("Vector dimensions:", EXPECTED_DIMENSION)
    print("Output file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
