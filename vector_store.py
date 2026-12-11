"""Step 4 & Step 5: Generate SentenceTransformer embeddings and store in ChromaDB."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

from chunker import SemanticChunk


@dataclass
class EmbeddingStats:
    """Telemetry for Step 4 (Embeddings)."""

    model_name: str
    num_chunks: int
    embedding_dim: int
    elapsed_seconds: float


@dataclass
class VectorStoreStats:
    """Telemetry for Step 5 (ChromaDB)."""

    collection_name: str
    persist_dir: str
    stored_count: int
    distance_metric: str


def embed_chunks(
    chunks: List[SemanticChunk],
    model: SentenceTransformer,
    model_name: str,
) -> Tuple[np.ndarray, EmbeddingStats]:
    """Encode all semantic chunks into normalized dense vectors."""
    t0 = time.perf_counter()
    texts = [c.text for c in chunks]
    embeddings = model.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )
    elapsed = time.perf_counter() - t0
    dim = int(embeddings.shape[1]) if len(embeddings) > 0 else 0

    stats = EmbeddingStats(
        model_name=model_name,
        num_chunks=len(chunks),
        embedding_dim=dim,
        elapsed_seconds=elapsed,
    )
    return np.asarray(embeddings, dtype=np.float32), stats


def store_in_chromadb(
    chunks: List[SemanticChunk],
    embeddings: np.ndarray,
    persist_dir: Path | str,
    collection_name: str,
) -> Tuple[chromadb.Collection, VectorStoreStats]:
    """Persist chunks, embeddings, and metadata in a ChromaDB collection."""
    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(persist_path))
    # Reset collection on each pipeline run so results are clean and reproducible
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[
            {
                "page_number": c.page_number,
                "section_title": c.section_title,
                "char_count": c.char_count,
                "word_count": c.word_count,
            }
            for c in chunks
        ],
    )

    stats = VectorStoreStats(
        collection_name=collection_name,
        persist_dir=str(persist_path),
        stored_count=collection.count(),
        distance_metric="cosine",
    )
    return collection, stats
