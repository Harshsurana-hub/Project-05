"""Step 1: Load PDF pages and extract text from page images via Tesseract OCR."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import pymupdf as fitz
import pytesseract
from PIL import Image


@dataclass
class PageExtraction:
    """Extraction result and telemetry for a single PDF page."""

    page_number: int
    text_layer_chars: int
    image_count: int
    ocr_chars: int
    method: str
    text: str


def extract_pdf_pages(
    pdf_path: Path | str,
    dpi: int = 300,
    lang: str = "eng",
) -> List[PageExtraction]:
    """Extract text from each page of a PDF, using Tesseract OCR for image-only pages."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc = fitz.open(path)
    results: List[PageExtraction] = []
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    try:
        for idx, page in enumerate(doc, start=1):
            native_text = page.get_text("text").strip()
            text_layer_chars = len(native_text)
            image_count = len(page.get_images(full=True))

            if text_layer_chars == 0:
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                ocr_text = pytesseract.image_to_string(
                    img, lang=lang, config="--psm 6"
                )
                results.append(
                    PageExtraction(
                        page_number=idx,
                        text_layer_chars=0,
                        image_count=image_count,
                        ocr_chars=len(ocr_text),
                        method=f"OCR ({dpi} DPI)",
                        text=ocr_text,
                    )
                )
            else:
                results.append(
                    PageExtraction(
                        page_number=idx,
                        text_layer_chars=text_layer_chars,
                        image_count=image_count,
                        ocr_chars=0,
                        method="Native Text",
                        text=native_text,
                    )
                )
    finally:
        doc.close()

    return results
