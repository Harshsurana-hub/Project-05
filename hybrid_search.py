"""Step 6: Hybrid Search combining ChromaDB dense retrieval and BM25Okapi lexical search."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Literal

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from chunker import SemanticChunk

SearchMode = Literal["hybrid", "dense", "bm25"]


@dataclass
class SearchResult:
    """Single retrieved passage with dense, lexical, and hybrid scores."""

    rank: int
    chunk_id: str
    page_number: int
    section_title: str
    text: str
    hybrid_score: float
    dense_score: float
    bm25_score: float


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    """Combines ChromaDB dense vector search with rank-bm25 lexical search via RRF."""

    def __init__(
        self,
        chunks: List[SemanticChunk],
        collection: chromadb.Collection,
        model: SentenceTransformer,
        rrf_k: int = 60,
        dense_weight: float = 0.55,
        bm25_weight: float = 0.45,
    ) -> None:
        self.chunks = chunks
        self.chunk_by_id: Dict[str, SemanticChunk] = {c.chunk_id: c for c in chunks}
        self.collection = collection
        self.model = model
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

        tokenized_corpus = [_tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(
        self,
        query: str,
        top_k: int = 3,
        mode: SearchMode = "hybrid",
    ) -> List[SearchResult]:
        """Retrieve top_k passages using 'hybrid', 'dense', or 'bm25' mode."""
        n_candidates = len(self.chunks)
        if n_candidates == 0:
            return []

        # 1. Dense retrieval from ChromaDB
        query_emb = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0].tolist()
        dense_res = self.collection.query(
            query_embeddings=[query_emb],
            n_results=n_candidates,
            include=["distances"],
        )
        dense_ids = dense_res["ids"][0]
        dense_distances = dense_res["distances"][0]
        dense_sim_map: Dict[str, float] = {
            cid: max(0.0, 1.0 - float(dist))
            for cid, dist in zip(dense_ids, dense_distances)
        }
        dense_rank_map: Dict[str, int] = {
            cid: r for r, cid in enumerate(dense_ids, start=1)
        }

        # 2. Lexical retrieval from BM25Okapi
        query_tokens = _tokenize(query)
        raw_bm25 = self.bm25.get_scores(query_tokens)
        max_bm25 = float(max(raw_bm25)) if len(raw_bm25) > 0 else 0.0
        bm25_norm_map: Dict[str, float] = {}
        for chunk, score in zip(self.chunks, raw_bm25):
            bm25_norm_map[chunk.chunk_id] = (
                float(score) / max_bm25 if max_bm25 > 0.0 else 0.0
            )
        bm25_sorted = sorted(
            self.chunks, key=lambda c: bm25_norm_map[c.chunk_id], reverse=True
        )
        bm25_rank_map: Dict[str, int] = {
            c.chunk_id: r for r, c in enumerate(bm25_sorted, start=1)
        }

        # 3. Combine scores according to requested mode
        scored_ids: List[tuple[str, float]] = []
        for chunk in self.chunks:
            cid = chunk.chunk_id
            if mode == "dense":
                score = dense_sim_map.get(cid, 0.0)
            elif mode == "bm25":
                score = bm25_norm_map.get(cid, 0.0)
            else:
                rrf_dense = self.dense_weight / (self.rrf_k + dense_rank_map[cid])
                rrf_bm25 = self.bm25_weight / (self.rrf_k + bm25_rank_map[cid])
                score = rrf_dense + rrf_bm25
            scored_ids.append((cid, score))

        scored_ids.sort(key=lambda item: item[1], reverse=True)
        top_items = scored_ids[:top_k]

        results: List[SearchResult] = []
        for rank_idx, (cid, h_score) in enumerate(top_items, start=1):
            chunk = self.chunk_by_id[cid]
            results.append(
                SearchResult(
                    rank=rank_idx,
                    chunk_id=cid,
                    page_number=chunk.page_number,
                    section_title=chunk.section_title,
                    text=chunk.text,
                    hybrid_score=h_score,
                    dense_score=dense_sim_map.get(cid, 0.0),
                    bm25_score=bm25_norm_map.get(cid, 0.0),
                )
            )
        return results
