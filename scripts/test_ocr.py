
import pytesseract
import shutil

# Locate the Tesseract executable
tesseract_path = shutil.which("tesseract")

if not tesseract_path:
    raise RuntimeError(
        "Tesseract not found. Install it and add it to PATH."
    )

print("Tesseract executable:", tesseract_path)
print("Tesseract version:")
print(pytesseract.get_tesseract_version())

print("\nAvailable OCR languages:")
print(pytesseract.get_languages(config=""))

print("\nOCR setup verified successfully!")
