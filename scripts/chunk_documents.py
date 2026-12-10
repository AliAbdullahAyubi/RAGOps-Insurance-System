
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime, timezone


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "data" / "processed" / "extracted_text"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

CHUNKS_FILE = OUTPUT_DIR / "document_chunks.jsonl"
REPORT_FILE = OUTPUT_DIR / "chunking_report.json"

# --------------------------------------------------
# CHUNKING CONFIGURATION
# --------------------------------------------------

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250

PAGE_PATTERN = re.compile(
    r"--- PAGE (\d+) ---\s*\[Extraction: ([^\]]+)\]\s*"
)


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(text: str) -> str:
    """Normalize extracted PDF/OCR text."""

    text = text.replace("\x00", "")
    text = text.replace("\ufeff", "")
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove excessive spaces while preserving line breaks.
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# --------------------------------------------------
# PAGE EXTRACTION
# --------------------------------------------------

def extract_pages(document_text: str) -> list:
    """Separate extracted text into individual PDF pages."""

    matches = list(PAGE_PATTERN.finditer(document_text))
    pages = []

    for index, match in enumerate(matches):

        page_number = int(match.group(1))
        extraction_method = match.group(2)

        start = match.end()

        if index + 1 < len(matches):
            end = matches[index + 1].start()
        else:
            end = len(document_text)

        page_text = clean_text(document_text[start:end])

        pages.append({
            "page_number": page_number,
            "extraction_method": extraction_method,
            "text": page_text
        })

    return pages


# --------------------------------------------------
# PARAGRAPH-AWARE CHUNKING
# --------------------------------------------------

def split_long_paragraph(paragraph: str) -> list:
    """Split an unusually long paragraph into overlapping pieces."""

    pieces = []
    start = 0

    while start < len(paragraph):

        end = start + CHUNK_SIZE
        piece = paragraph[start:end].strip()

        if piece:
            pieces.append(piece)

        if end >= len(paragraph):
            break

        start = end - CHUNK_OVERLAP

    return pieces


def create_chunks(text: str) -> list:
    """Create chunks while preserving paragraph boundaries."""

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:

        # Handle paragraphs larger than the chunk size.
        if len(paragraph) > CHUNK_SIZE:

            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            chunks.extend(split_long_paragraph(paragraph))
            continue

        candidate = (
            f"{current_chunk}\n\n{paragraph}"
            if current_chunk
            else paragraph
        )

        if len(candidate) <= CHUNK_SIZE:
            current_chunk = candidate

        else:
            if current_chunk:
                chunks.append(current_chunk.strip())

                # Carry a small amount of context forward.
                overlap = current_chunk[-CHUNK_OVERLAP:].strip()
                current_chunk = f"{overlap}\n\n{paragraph}"

            else:
                current_chunk = paragraph

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


# --------------------------------------------------
# DOCUMENT PROCESSING
# --------------------------------------------------

def process_document(text_file: Path) -> list:

    print(f"\nProcessing: {text_file.name}")

    document_text = text_file.read_text(encoding="utf-8")
    pages = extract_pages(document_text)

    if not pages:
        raise ValueError(
            f"No page markers found in {text_file.name}"
        )

    document_id = text_file.stem
    source_filename = f"{document_id}.pdf"

    document_chunks = []
    chunk_index = 0

    for page in pages:

        page_text = page["text"]

        if not page_text:
            continue

        page_chunks = create_chunks(page_text)

        for chunk_text in page_chunks:

            chunk_index += 1

            content_hash = hashlib.sha256(
                chunk_text.encode("utf-8")
            ).hexdigest()

            chunk_id = hashlib.sha256(
                f"{document_id}:{page['page_number']}:"
                f"{chunk_index}:{content_hash}".encode("utf-8")
            ).hexdigest()

            document_chunks.append({
                "chunk_id": chunk_id,
                "document_id": document_id,
                "source_filename": source_filename,
                "page_number": page["page_number"],
                "extraction_method": page["extraction_method"],
                "chunk_index": chunk_index,
                "content": chunk_text,
                "character_count": len(chunk_text),
                "content_hash": content_hash
            })

    print("Pages found:", len(pages))
    print("Chunks created:", len(document_chunks))

    return document_chunks


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    text_files = sorted(INPUT_DIR.glob("*.txt"))

    if not text_files:
        raise FileNotFoundError(
            f"No extracted text files found in {INPUT_DIR}"
        )

    all_chunks = []
    document_reports = []

    for text_file in text_files:

        try:
            chunks = process_document(text_file)

            all_chunks.extend(chunks)

            document_reports.append({
                "document": text_file.name,
                "chunks": len(chunks),
                "status": "success"
            })

        except Exception as error:

            print("ERROR:", error)

            document_reports.append({
                "document": text_file.name,
                "status": "failed",
                "error": str(error)
            })

    # Save chunks in JSON Lines format.
    with CHUNKS_FILE.open("w", encoding="utf-8") as file:

        for chunk in all_chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    report = {
        "dataset": "UBL Insurance Policies",
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "total_documents": len(text_files),
        "successful_documents": sum(
            item["status"] == "success"
            for item in document_reports
        ),
        "failed_documents": sum(
            item["status"] == "failed"
            for item in document_reports
        ),
        "total_chunks": len(all_chunks),
        "average_chunk_characters": (
            round(
                sum(c["character_count"] for c in all_chunks)
                / len(all_chunks),
                2
            )
            if all_chunks else 0
        ),
        "documents": document_reports,
        "output_file": str(CHUNKS_FILE.relative_to(BASE_DIR))
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n====================================")
    print("CHUNKING COMPLETED")
    print("====================================")
    print("Documents:", len(text_files))
    print("Total chunks:", len(all_chunks))
    print("Output:", CHUNKS_FILE)
    print("Report:", REPORT_FILE)


if __name__ == "__main__":
    main()
