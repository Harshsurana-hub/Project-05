"""Step 3: Semantic chunking using sentence embeddings while preserving page & chunk metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from text_cleaner import CleanedPage


@dataclass
class SemanticChunk:
    """A semantically coherent chunk of text with provenance metadata."""

    chunk_id: str
    page_number: int
    section_title: str
    text: str
    char_count: int
    word_count: int


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences while keeping section headings intact."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sentences: List[str] = []
    for para in paragraphs:
        # Split on sentence boundaries followed by whitespace and uppercase/digit
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", para)
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def _extract_section_title(page_text: str, page_number: int) -> str:
    """Extract the leading numbered section title if present, else fallback."""
    first_line = page_text.splitlines()[0].strip() if page_text.strip() else ""
    if re.match(r"^\d+\.\s+", first_line) and len(first_line) <= 100:
        return first_line
    return f"Page {page_number} Content"


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def semantic_chunk_pages(
    cleaned_pages: List[CleanedPage],
    model: SentenceTransformer,
    max_chunk_chars: int = 650,
    min_chunk_chars: int = 180,
    similarity_threshold: float = 0.45,
) -> List[SemanticChunk]:
    """Split cleaned pages into semantic chunks using inter-sentence cosine similarity."""
    chunks: List[SemanticChunk] = []
    global_idx = 0

    for page in cleaned_pages:
        sentences = _split_sentences(page.text)
        if not sentences:
            continue

        section_title = _extract_section_title(page.text, page.page_number)

        # Compute sentence embeddings to detect semantic topic shifts
        sent_embeddings = model.encode(
            sentences, normalize_embeddings=True, show_progress_bar=False
        )

        current_sents: List[str] = [sentences[0]]
        for i in range(1, len(sentences)):
            next_sent = sentences[i]
            candidate_len = len(" ".join(current_sents)) + 1 + len(next_sent)
            sim = _cosine_similarity(sent_embeddings[i - 1], sent_embeddings[i])

            # Break chunk if max length exceeded or semantic shift occurs after min length
            current_len = len(" ".join(current_sents))
            should_split = candidate_len > max_chunk_chars or (
                current_len >= min_chunk_chars and sim < similarity_threshold
            )

            if should_split:
                chunk_text = " ".join(current_sents).strip()
                global_idx += 1
                chunks.append(
                    SemanticChunk(
                        chunk_id=f"p{page.page_number:02d}_c{global_idx:03d}",
                        page_number=page.page_number,
                        section_title=section_title,
                        text=chunk_text,
                        char_count=len(chunk_text),
                        word_count=len(chunk_text.split()),
                    )
                )
                current_sents = [next_sent]
            else:
                current_sents.append(next_sent)

        if current_sents:
            chunk_text = " ".join(current_sents).strip()
            global_idx += 1
            chunks.append(
                SemanticChunk(
                    chunk_id=f"p{page.page_number:02d}_c{global_idx:03d}",
                    page_number=page.page_number,
                    section_title=section_title,
                    text=chunk_text,
                    char_count=len(chunk_text),
                    word_count=len(chunk_text.split()),
                )
            )

    return chunks
