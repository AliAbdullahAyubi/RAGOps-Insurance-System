
import json
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "processed" / "embedded_chunks.jsonl"

def main():

    records = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    if not records:
        raise ValueError("No embedded records found.")

    vectors = np.array(
        [record["embedding"] for record in records],
        dtype=np.float32
    )

    print("Total records:", len(records))
    print("Vector matrix shape:", vectors.shape)
    print("Expected dimensions: 384")
    print("All finite values:", np.isfinite(vectors).all())

    norms = np.linalg.norm(vectors, axis=1)

    print("Minimum vector norm:", norms.min())
    print("Maximum vector norm:", norms.max())

    assert vectors.shape == (len(records), 384)
    assert np.isfinite(vectors).all()
    assert np.allclose(norms, 1.0, atol=1e-3)

    print("\nAll embedding validation checks passed!")

if __name__ == "__main__":
    main()
