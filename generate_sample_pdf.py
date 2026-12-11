"""Generate a 12-page scanned/image-based PDF with 0 native text-layer characters."""

from __future__ import annotations

import io
import textwrap
from pathlib import Path
from typing import List, Tuple

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

HEADER_TEXT = "CONFIDENTIAL RESEARCH REPORT | ENTERPRISE AI & RAG SYSTEMS"
FOOTER_TEXT = "Internal Technical Brief - All Rights Reserved"
DUPLICATE_NOTICE = (
    "Compliance Notice: All retrieval benchmarks in this technical brief are "
    "reproducible under deterministic seed settings and offline index snapshots."
)

# 12 distinct technical sections (one per page) for realistic RAG & evaluation
PAGES_CONTENT: List[Tuple[str, List[str]]] = [
    (
        "1. Executive Summary: Image-Based PDF Retrieval",
        [
            "Enterprise archives frequently store contracts, invoices, engineering specs, "
            "and scanned research reports as rasterized PDF documents without an embedded "
            "text layer. Standard PDF parsers return zero characters on such files.",
            "To unlock these documents for Retrieval-Augmented Generation (RAG), each page "
            "must be rasterized at high resolution (300 DPI) and processed with Optical "
            "Character Recognition (OCR) using Tesseract before downstream indexing.",
            DUPLICATE_NOTICE,
        ],
    ),
    (
        "2. OCR Pipeline Architecture & DPI Selection",
        [
            "Rendering PDF pages at 300 DPI provides an optimal balance between character "
            "recognition accuracy and memory consumption. Lower resolutions such as 72 DPI "
            "or 150 DPI often merge thin glyphs like 'rn' into 'm' or misread punctuation.",
            "PyMuPDF (fitz) converts each PDF page into an RGB pixmap using a scaling "
            "matrix of 300/72. Tesseract then extracts plain text with layout preservation "
            "enabled via page segmentation mode 6.",
            DUPLICATE_NOTICE,
        ],
    ),
    (
        "3. Text Cleaning & Noise Reduction Methodology",
        [
            "Raw OCR output contains recurring headers, footers, page numbers, irregular "
            "whitespace, and duplicated boilerplate notices. Passing uncleaned text into "
            "an embedding model dilutes vector representations and degrades retrieval.",
            "A disciplined five-stage cleaning pipeline applies: (1) Whitespace Removal, "
            "(2) Header and Footer Removal, (3) Page Number Removal, (4) Duplicate Text "
            "Removal, and (5) Text Normalization using Unicode NFKC.",
        ],
    ),
    (
        "4. Semantic Chunking vs. Fixed-Size Splitting",
        [
            "Fixed-size character splitting often severs sentences mid-thought and mixes "
            "unrelated topics within the same chunk. Semantic chunking groups consecutive "
            "sentences whose embedding cosine similarity remains above a threshold.",
            "When a sharp topic shift is detected—indicated by a drop in inter-sentence "
            "similarity—a new chunk boundary is created. Each chunk retains metadata "
            "including page number, section title, and unique chunk ID.",
        ],
    ),
    (
        "5. Dense Vector Embeddings with Sentence-Transformers",
        [
            "Dense retrieval maps text chunks into a 384-dimensional vector space using "
            "pretrained bi-encoder models such as all-MiniLM-L6-v2. Semantically related "
            "queries and passages cluster closely even without exact keyword overlap.",
            "Normalized embeddings allow cosine similarity to be computed via inner "
            "product. For example, a query about 'optical scanning resolution' matches "
            "passages discussing '300 DPI rasterization' with high semantic affinity.",
        ],
    ),
    (
        "6. Vector Storage and Indexing in ChromaDB",
        [
            "ChromaDB serves as the local vector database storing chunk documents, dense "
            "embeddings, and structured metadata. Using HNSW (Hierarchical Navigable Small "
            "World) indexing, ChromaDB achieves sub-millisecond approximate nearest-neighbor "
            "search over thousands of document chunks.",
            "Storing page numbers and chunk IDs alongside vectors enables exact provenance "
            "tracking so downstream applications can cite the precise scanned page.",
        ],
    ),
    (
        "7. Lexical Retrieval with BM25Okapi",
        [
            "While dense embeddings excel at paraphrased queries, they can underperform on "
            "exact acronyms, error codes, model identifiers, or rare technical terms such "
            "as 'NFKC', 'HNSW', or 'BM25Okapi'.",
            "BM25Okapi scores passages using term frequency saturation and inverse document "
            "frequency (IDF), ensuring exact lexical matches receive strong weight.",
        ],
    ),
    (
        "8. Hybrid Search & Reciprocal Rank Fusion (RRF)",
        [
            "Hybrid search combines dense vector similarity from ChromaDB with sparse "
            "lexical scores from BM25Okapi. Reciprocal Rank Fusion (RRF) merges ranked "
            "lists using the formula 1 / (k + rank), where k is typically 60.",
            "By fusing both signals, hybrid retrieval consistently outperforms standalone "
            "dense or lexical search across diverse enterprise query distributions.",
        ],
    ),
    (
        "9. Retrieval Evaluation Metrics: Precision, Recall & Hit Rate",
        [
            "Evaluating a RAG pipeline without an LLM focuses on retrieval quality against "
            "annotated ground-truth page mappings. Precision@K measures the fraction of "
            "top-K retrieved chunks that belong to relevant pages.",
            "Recall@K measures how many of the ground-truth relevant pages were recovered "
            "within the top-K results, while Hit Rate@K checks whether at least one "
            "relevant passage appears in the top-K candidates.",
        ],
    ),
    (
        "10. Ranking Quality: MRR and NDCG@K",
        [
            "Mean Reciprocal Rank (MRR) rewards systems that place the first relevant "
            "passage at rank 1 rather than rank 3. Normalized Discounted Cumulative Gain "
            "(NDCG@K) accounts for graded relevance and logarithmic position discounting.",
            "Together, MRR and NDCG@K quantify whether the highest-ranked passage returned "
            "directly to the user is genuinely the most informative answer.",
        ],
    ),
    (
        "11. Ablation Analysis & Query-Passage Semantic Alignment",
        [
            "Running an ablation study compares Dense-only, BM25-only, and Hybrid RRF "
            "configurations on the same benchmark query set. This quantifies the exact "
            "lift provided by hybrid fusion.",
            "Additionally, Query-Passage Cosine Similarity measures semantic alignment "
            "between user questions and top-1 retrieved passages even without an LLM.",
        ],
    ),
    (
        "12. Production Deployment & Security Considerations",
        [
            "In regulated industries such as healthcare and finance, running local OCR "
            "with Tesseract, local embeddings with Sentence-Transformers, and local "
            "ChromaDB storage ensures sensitive scanned PDFs never leave the premise.",
            "Deterministic cleaning, metadata provenance, and automated evaluation suites "
            "form the foundation for auditable, zero-hallucination document search.",
        ],
    ),
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a clean sans-serif TrueType font if available, else Pillow default."""
    candidate_paths = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for font_path in candidate_paths:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def render_page_image(
    page_num: int,
    total_pages: int,
    title: str,
    paragraphs: List[str],
    width: int = 1654,
    height: int = 2339,
) -> Image.Image:
    """Render a single page as a 200+ DPI A4-like raster image with header/footer/noise."""
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    header_font = _load_font(26)
    title_font = _load_font(42)
    body_font = _load_font(32)
    footer_font = _load_font(26)

    margin_x = 120
    # Header
    draw.text((margin_x, 70), HEADER_TEXT, fill=(90, 90, 90), font=header_font)
    draw.line([(margin_x, 115), (width - margin_x, 115)], fill=(180, 180, 180), width=2)

    # Section Title
    y = 180
    for line in textwrap.wrap(title, width=52):
        draw.text((margin_x, y), line, fill=(15, 23, 42), font=title_font)
        y += 58

    y += 35

    # Body paragraphs (with intentional extra spacing on some lines for Step 2 cleaning)
    for idx, para in enumerate(paragraphs):
        # Add a ligature/smart-quote character on page 3/5/12 to test Text Normalization
        text_to_render = para
        if idx == 0 and page_num in (3, 5, 12):
            text_to_render = text_to_render.replace('"', "\u201c", 1).replace("'", "\u2019")
        wrapped = textwrap.wrap(text_to_render, width=68)
        for line in wrapped:
            draw.text((margin_x, y), line, fill=(30, 30, 30), font=body_font)
            y += 48
        y += 42  # paragraph gap

    # Footer & Page Number (separate vertical lines so OCR reads page number independently)
    draw.line(
        [(margin_x, height - 165), (width - margin_x, height - 165)],
        fill=(180, 180, 180),
        width=2,
    )
    draw.text((margin_x, height - 140), FOOTER_TEXT, fill=(90, 90, 90), font=footer_font)
    page_label = f"Page {page_num} of {total_pages}"
    draw.text((width // 2 - 80, height - 95), page_label, fill=(90, 90, 90), font=footer_font)

    return img


def generate_scanned_pdf(output_path: Path | str = "data/sample_scanned_report.pdf") -> Path:
    """Create a 12-page image-only PDF (0 native text-layer chars) and return its path."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()
    total_pages = len(PAGES_CONTENT)
    # Standard A4 in points: 595 x 842
    page_rect = fitz.Rect(0, 0, 595, 842)

    for idx, (title, paragraphs) in enumerate(PAGES_CONTENT, start=1):
        img = render_page_image(idx, total_pages, title, paragraphs)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        pdf_page = doc.new_page(width=page_rect.width, height=page_rect.height)
        pdf_page.insert_image(page_rect, stream=buf.getvalue())

    doc.save(out)
    doc.close()
    return out


if __name__ == "__main__":
    pdf_file = generate_scanned_pdf()
    check_doc = fitz.open(pdf_file)
    total_text_chars = sum(len(p.get_text("text").strip()) for p in check_doc)
    total_images = sum(len(p.get_images()) for p in check_doc)
    print(f"Generated: {pdf_file}")
    print(f"Pages: {len(check_doc)}, Native text chars: {total_text_chars}, Images: {total_images}")
    check_doc.close()
