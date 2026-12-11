# Image-Based PDF RAG & Hybrid Search Pipeline

A modular Python 3.13 pipeline for extracting text from scanned/image-based PDFs (0 native text-layer characters) using **PyMuPDF** + **Tesseract OCR**, applying a 5-stage text cleaning pipeline, semantic chunking, **Sentence-Transformers** embeddings, **ChromaDB** vector indexing, **Hybrid Search** (ChromaDB + BM25Okapi via Reciprocal Rank Fusion), and **5-method retrieval evaluation**.

## Project Structure

- `config.py` — Centralized pipeline configuration and defaults.
- `generate_sample_pdf.py` — Generates a 12-page scanned/image-only PDF (`data/sample_scanned_report.pdf`) with 0 native text-layer characters.
- `ocr_extractor.py` — **Step 1**: Renders image-only PDF pages at 300 DPI via PyMuPDF and extracts text via Tesseract OCR.
- `text_cleaner.py` — **Step 2**: 5-stage cleaning (`Whitespace Removal`, `Header and Footer Removal`, `Page Number Removal`, `Duplicate Text Removal`, `Text Normalization`) with operation counts.
- `chunker.py` — **Step 3**: Sentence-embedding semantic chunking preserving `page_number`, `section_title`, and `chunk_id`.
- `vector_store.py` — **Step 4 & Step 5**: Generates dense embeddings with `sentence-transformers` and persists them in `chromadb`.
- `hybrid_search.py` — **Step 6**: Hybrid retrieval combining ChromaDB dense similarity and `rank-bm25` (`BM25Okapi`) lexical search via Reciprocal Rank Fusion (RRF).
- `evaluate.py` — **Step 7**: Runs 5 distinct evaluation methods (Precision@K & Recall@K, MRR & NDCG@K, Hit Rate@K, Dense vs. BM25 vs. Hybrid Ablation, and Semantic Alignment & Term Coverage).
- `pipeline.py` — Main CLI orchestrator printing Steps 0–7 in clean, screenshot-ready terminal logs.

## Prerequisites

1. **Python 3.13**
2. **Tesseract OCR** binary installed on your system:
   - **macOS**: `brew install tesseract`
   - **Ubuntu/Debian**: `sudo apt-get install tesseract-ocr`
   - **Windows**: Install from UB-Mannheim Tesseract releases and add to `PATH`.

## Setup

```bash
# Create and activate a Python 3.13 virtual environment
uv venv --python 3.13 .venv
source .venv/bin/activate

# Install Python dependencies
uv pip install -r requirements.txt
```

*(Alternatively, using standard `venv` + `pip`: `python3.13 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*

## Running the Pipeline

Run on the auto-generated 12-page scanned PDF:

```bash
python pipeline.py --team "Your Name / Team"
```

Run on your own scanned PDF:

```bash
python pipeline.py --pdf path/to/scanned_document.pdf --team "Your Name / Team" --top-k 3
```

Force regeneration of the 12-page sample scanned PDF:

```bash
python pipeline.py --regenerate-sample
```
