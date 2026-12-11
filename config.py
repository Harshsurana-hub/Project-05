"""Centralized configuration for the Image-Based PDF RAG & Hybrid Search pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class PipelineConfig:
    """Configuration parameters for all pipeline steps."""

    # Student / Team & Run Metadata (Step 0)
    student_or_team: str = "Project-05 RAG Team"
    default_pdf_path: Path = Path("data/sample_scanned_report.pdf")
    chroma_persist_dir: Path = Path("chroma_db")
    collection_name: str = "scanned_pdf_rag"
    llm_status: str = "none (direct passage retrieval)"

    # Step 1: OCR Extraction
    ocr_dpi: int = 300
    ocr_lang: str = "eng"

    # Step 2: Text Cleaning
    header_patterns: List[str] = field(
        default_factory=lambda: [
            r"^CONFIDENTIAL RESEARCH REPORT\s*\|\s*ENTERPRISE AI\s*&\s*RAG SYSTEMS$",
        ]
    )
    footer_patterns: List[str] = field(
        default_factory=lambda: [
            r"^Internal Technical Brief\s*[•·\-]\s*All Rights Reserved$",
        ]
    )

    # Step 3: Semantic Chunking
    embedding_model_name: str = "all-MiniLM-L6-v2"
    max_chunk_chars: int = 650
    min_chunk_chars: int = 180
    similarity_threshold: float = 0.45

    # Step 6: Hybrid Search
    top_k: int = 3
    rrf_k: int = 60
    dense_weight: float = 0.55
    bm25_weight: float = 0.45

    # Console formatting
    line_width: int = 78
