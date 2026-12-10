
import fitz
import pytesseract
import shutil
import json
import re

from PIL import Image
from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "extracted_text"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Verify Tesseract installation
tesseract_path = shutil.which("tesseract")

if not tesseract_path:
    raise RuntimeError(
        "Tesseract OCR is not installed or not in PATH."
    )

print("Tesseract:", tesseract_path)


# --------------------------------------------------
# 2. TEXT NORMALIZATION
# --------------------------------------------------

def normalize_text(text):
    """Normalize extracted text without removing useful content."""

    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# --------------------------------------------------
# 3. OCR FUNCTION
# --------------------------------------------------

def perform_ocr(page):
    """Render a PDF page and extract text using OCR."""

    # Render at approximately 300 DPI
    zoom = 300 / 72

    matrix = fitz.Matrix(zoom, zoom)

    pixmap = page.get_pixmap(
        matrix=matrix,
        alpha=False
    )

    image_bytes = pixmap.tobytes("png")

    image = Image.open(
        BytesIO(image_bytes)
    )

    text = pytesseract.image_to_string(
        image,
        lang="eng",
        config="--oem 3 --psm 6"
    )

    return normalize_text(text)


# --------------------------------------------------
# 4. HYBRID PDF EXTRACTION
# --------------------------------------------------

def process_pdf(pdf_path):

    print("\nProcessing:", pdf_path.name)

    document = fitz.open(pdf_path)

    document_text = []

    total_pages = len(document)

    normal_extraction_pages = 0
    ocr_pages = 0
    failed_pages = 0

    for page_index, page in enumerate(document):

        page_number = page_index + 1

        print(
            f"Processing page {page_number}/{total_pages}"
        )

        # Attempt normal extraction
        text = normalize_text(
            page.get_text("text")
        )

        extraction_method = "text_extraction"

        # If no meaningful text, apply OCR
        if len(text) < 20:

            print("  Applying OCR...")

            try:
                text = perform_ocr(page)

                extraction_method = "ocr"

                ocr_pages += 1

            except Exception as error:

                print("  OCR failed:", error)

                extraction_method = "failed"

                failed_pages += 1

        else:

            normal_extraction_pages += 1

        document_text.append(
            f"\n\n--- PAGE {page_number} ---\n"
            f"[Extraction: {extraction_method}]\n\n"
            f"{text}"
        )

    document.close()

    final_text = "\n".join(document_text)

    # Save extracted document
    output_path = (
        OUTPUT_DIR / f"{pdf_path.stem}.txt"
    )

    output_path.write_text(
        final_text,
        encoding="utf-8"
    )

    # Document report
    result = {
        "document_id": pdf_path.stem,
        "filename": pdf_path.name,
        "total_pages": total_pages,
        "normal_extraction_pages": normal_extraction_pages,
        "ocr_pages": ocr_pages,
        "failed_pages": failed_pages,
        "total_characters": len(final_text),
        "successful_extraction": (
            len(final_text.strip()) > 0
            and failed_pages == 0
        ),
        "output_file": str(
            output_path.relative_to(BASE_DIR)
        )
    }

    print("\nDocument completed!")
    print(json.dumps(result, indent=4))

    return result


# --------------------------------------------------
# 5. PROCESS ENTIRE DATASET
# --------------------------------------------------

def main():

    pdf_files = sorted(
        RAW_DIR.glob("*.pdf")
    )

    if not pdf_files:

        print("No PDF documents found.")

        return

    dataset_results = []

    for pdf_path in pdf_files:

        try:

            result = process_pdf(pdf_path)

            dataset_results.append(result)

        except Exception as error:

            print(
                f"Failed to process {pdf_path.name}: {error}"
            )

            dataset_results.append({
                "filename": pdf_path.name,
                "error": str(error),
                "successful_extraction": False
            })

    # Save extraction report
    report = {
        "dataset": "UBL Insurance Policies",
        "processed_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_documents": len(dataset_results),
        "documents": dataset_results
    }

    report_path = (
        BASE_DIR
        / "data"
        / "processed"
        / "hybrid_extraction_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n====================================")
    print("HYBRID EXTRACTION COMPLETED")
    print("====================================")

    print(
        "Documents processed:",
        len(dataset_results)
    )

    print(
        "Report:",
        report_path
    )


if __name__ == "__main__":
    main()
