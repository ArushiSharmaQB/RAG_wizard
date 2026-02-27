from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import csv

from pypdf import PdfReader
import docx
from pptx import Presentation
import openpyxl

# ✅ OCR for images
from PIL import Image
import pytesseract

SUPPORTED_EXTS = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".xlsm", ".csv", ".txt", ".md",
    ".jpg", ".jpeg", ".png"
}


def iter_supported_files(path: Path) -> List[Path]:
    """
    Returns supported files from:
    - a single file path, or
    - a folder (recursive search)

    Skips macOS metadata files like:
      - __MACOSX/
      - ._filename.pdf
    """
    if path.is_file():
        return [path]

    files: List[Path] = []

    for p in path.rglob("*"):
        if not p.is_file():
            continue

        # 🔥 Skip macOS junk folders inside ZIP archives
        if "__MACOSX" in p.parts:
            continue

        # 🔥 Skip macOS hidden resource files
        if p.name.startswith("._"):
            continue

        if p.suffix.lower() in SUPPORTED_EXTS:
            files.append(p)

    return files


def read_pdf(path: Path) -> str:
    """
    1) Try normal PDF text extraction
    2) If extracted text is too small, fallback to OCR on rendered pages
    """
    reader = PdfReader(str(path))
    parts = []

    # 1) normal text extraction
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            parts.append(txt)

    extracted = "\n".join(parts).strip()
    if len(extracted) >= 300:  # enough text, don't OCR
        return extracted

    # 2) OCR fallback for scanned PDFs
    try:
        from pdf2image import convert_from_path
        images = convert_from_path(str(path), dpi=200, first_page=1, last_page=min(3, len(reader.pages)))
        ocr_parts = []
        for img in images:
            ocr_parts.append(pytesseract.image_to_string(img) or "")
        ocr_text = "\n".join(ocr_parts).strip()
        return ocr_text if ocr_text else extracted
    except Exception:
        # If pdf2image/poppler isn't installed, return what we got
        return extracted


def read_docx(path: Path) -> str:
    d = docx.Document(str(path))
    return "\n".join(p.text for p in d.paragraphs if p.text.strip())


def read_pptx(path: Path) -> str:
    prs = Presentation(str(path))
    parts = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                t = shape.text.strip()
                if t:
                    parts.append(t)
    return "\n".join(parts)


def read_xlsx(path: Path) -> str:
    wb = openpyxl.load_workbook(str(path), data_only=True)
    parts = []
    for sheet in wb.worksheets:
        parts.append(f"Sheet: {sheet.title}")
        for row in sheet.iter_rows(values_only=True):
            cells = [str(c) for c in row if c is not None and str(c).strip()]
            if cells:
                parts.append("\t".join(cells))
    return "\n".join(parts)


def read_csv(path: Path) -> str:
    parts = []
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            cells = [c.strip() for c in row if c and c.strip()]
            if cells:
                parts.append("\t".join(cells))
    return "\n".join(parts)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_image(path: Path) -> str:
    """
    OCR an image into text using Tesseract.
    Works for .jpg/.jpeg/.png.
    """
    img = Image.open(str(path)).convert("RGB")
    text = pytesseract.image_to_string(img)
    return text or ""


def load_text(path: Path) -> Tuple[str, str]:
    """
    Load a supported file and return (doc_id, text).
    doc_id is the absolute path (stable unique id).
    """
    ext = path.suffix.lower()

    if ext == ".pdf":
        text = read_pdf(path)
    elif ext == ".docx":
        text = read_docx(path)
    elif ext == ".pptx":
        text = read_pptx(path)
    elif ext in {".xlsx", ".xlsm"}:
        text = read_xlsx(path)
    elif ext == ".csv":
        text = read_csv(path)
    elif ext in {".jpg", ".jpeg", ".png"}:
        text = read_image(path)
    else:
        text = read_text(path)

    doc_id = str(path.resolve())
    return doc_id, text