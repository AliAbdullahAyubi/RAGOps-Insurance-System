
import fitz
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
TEXT_DIR = PROCESSED_DIR / "extracted_text"

# Create output directories
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
TEXT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_sha256(file_path):
    """Calculate a document's SHA-256 fingerprint."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(8192), b""):
            sha256.update(block)

    return sha256.hexdigest()


def inspect_pdf(pdf_path):
    """Extract and inspect one PDF document."""

    print(f"\nInspecting: {pdf_path.name}")

    document = fitz.open(pdf_path)

    extracted_pages = []
    total_characters = 0
    empty_pages = 0

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text")

        cleaned_text = " ".join(text.split())

        if not cleaned_text:
            empty_pages += 1

        total_characters += len(cleaned_text)

        extracted_pages.append({
            "page_number": page_number,
            "text": text,
            "character_count": len(cleaned_text)
        })

    page_count = len(document)

    # Combine page text while preserving page references
    full_text = ""

    for page in extracted_pages:
        full_text += (
            f"\n\n--- PAGE {page['page_number']} ---\n\n"
            f"{page['text']}"
        )

    # Save extracted text
    text_output = TEXT_DIR / f"{pdf_path.stem}.txt"
    text_output.write_text(
        full_text,
        encoding="utf-8"
    )

    # Build document metadata
    metadata = {
        "document_id": pdf_path.stem,
        "filename": pdf_path.name,
        "file_size_bytes": pdf_path.stat().st_size,
        "sha256": calculate_sha256(pdf_path),
        "page_count": page_count,
        "total_characters": total_characters,
        "empty_pages": empty_pages,
        "extractable_pages": page_count - empty_pages,
        "text_extraction_success": total_characters > 0,
        "text_file": str(text_output.relative_to(BASE_DIR)),
        "sample_text": full_text[:500]
    }

    document.close()

    return metadata


def main():

    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF documents found!")
        print(f"Please place PDFs inside: {RAW_DIR}")
        return

    print("=" * 60)
    print("RAGOps - DATASET INSPECTION")
    print("=" * 60)

    inventory = []

    for pdf_path in pdf_files:

        try:
            metadata = inspect_pdf(pdf_path)

            inventory.append(metadata)

            print("Pages:", metadata["page_count"])
            print("Characters:", metadata["total_characters"])
            print("Empty pages:", metadata["empty_pages"])
            print("SHA-256:", metadata["sha256"][:16])

        except Exception as error:

            print(f"ERROR processing {pdf_path.name}: {error}")

            inventory.append({
                "filename": pdf_path.name,
                "error": str(error),
                "text_extraction_success": False
            })

    # Save dataset inventory
    report = {
        "dataset_name": "UBL Insurance Policy Documents",
        "inspection_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_documents": len(inventory),
        "documents": inventory
    }

    output_file = PROCESSED_DIR / "dataset_inventory.json"

    output_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 60)

    print("Total documents:", len(inventory))
    print("Inventory saved:", output_file)


if __name__ == "__main__":
    main()
