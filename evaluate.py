"""Step 7: Five distinct evaluation methods for the Image-Based PDF RAG pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Set

import numpy as np
from sentence_transformers import SentenceTransformer

from hybrid_search import HybridRetriever, SearchMode


@dataclass
class EvalQuery:
    """Benchmark query with ground-truth relevant page numbers and expected keywords."""

    query: str
    relevant_pages: Set[int]
    expected_terms: List[str]


DEFAULT_EVAL_QUERIES: List[EvalQuery] = [
    EvalQuery(
        query="Why is 300 DPI used when rasterizing PDF pages for Tesseract OCR?",
        relevant_pages={1, 2},
        expected_terms=["300 dpi", "tesseract", "pixmap"],
    ),
    EvalQuery(
        query="What are the five stages of the text cleaning pipeline?",
        relevant_pages={3},
        expected_terms=["whitespace", "header", "page number", "duplicate", "nfkc"],
    ),
    EvalQuery(
        query="How does semantic chunking decide where to split sentences?",
        relevant_pages={4},
        expected_terms=["cosine similarity", "threshold", "topic"],
    ),
    EvalQuery(
        query="How does ChromaDB index dense embeddings for fast nearest-neighbor search?",
        relevant_pages={5, 6},
        expected_terms=["chromadb", "hnsw", "embeddings"],
    ),
    EvalQuery(
        query="How does Reciprocal Rank Fusion combine BM25Okapi and dense search?",
        relevant_pages={7, 8},
        expected_terms=["bm25okapi", "rrf", "reciprocal rank fusion"],
    ),
    EvalQuery(
        query="What is the difference between MRR and NDCG@K in retrieval evaluation?",
        relevant_pages={9, 10},
        expected_terms=["mrr", "ndcg", "rank"],
    ),
    EvalQuery(
        query="Why run Tesseract, Sentence-Transformers, and ChromaDB locally in finance or healthcare?",
        relevant_pages={12},
        expected_terms=["healthcare", "finance", "local"],
    ),
]


@dataclass
class EvaluationSummary:
    """Aggregated results across all 5 evaluation methods."""

    k: int
    num_queries: int
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    hit_rate_at_k: float
    ablation_scores: Dict[str, Dict[str, float]]
    mean_top1_cosine: float
    mean_term_coverage: float
    per_query_rows: List[Dict[str, object]]


def _ndcg_at_k(retrieved_pages: List[int], relevant_pages: Set[int], k: int) -> float:
    """Compute binary NDCG@K using unique relevant page hits."""
    dcg = 0.0
    seen_rel: Set[int] = set()
    for idx, page in enumerate(retrieved_pages[:k], start=1):
        if page in relevant_pages and page not in seen_rel:
            dcg += 1.0 / math.log2(idx + 1)
            seen_rel.add(page)

    ideal_hits = min(len(relevant_pages), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _evaluate_mode(
    retriever: HybridRetriever,
    queries: List[EvalQuery],
    k: int,
    mode: SearchMode,
) -> Dict[str, float]:
    precisions: List[float] = []
    recalls: List[float] = []
    rrs: List[float] = []
    ndcgs: List[float] = []
    hits: List[float] = []

    for eq in queries:
        results = retriever.search(eq.query, top_k=k, mode=mode)
        ret_pages = [r.page_number for r in results]
        rel_hits_in_k = sum(1 for p in ret_pages if p in eq.relevant_pages)
        unique_rel_in_k = len(set(ret_pages) & eq.relevant_pages)

        precisions.append(rel_hits_in_k / max(len(ret_pages), 1))
        recalls.append(unique_rel_in_k / max(len(eq.relevant_pages), 1))
        hits.append(1.0 if unique_rel_in_k > 0 else 0.0)
        ndcgs.append(_ndcg_at_k(ret_pages, eq.relevant_pages, k))

        rr = 0.0
        for rank_idx, p in enumerate(ret_pages, start=1):
            if p in eq.relevant_pages:
                rr = 1.0 / rank_idx
                break
        rrs.append(rr)

    return {
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "mrr": float(np.mean(rrs)),
        "ndcg": float(np.mean(ndcgs)),
        "hit_rate": float(np.mean(hits)),
    }


def run_five_method_evaluation(
    retriever: HybridRetriever,
    model: SentenceTransformer,
    eval_queries: List[EvalQuery] | None = None,
    k: int = 3,
) -> EvaluationSummary:
    """Run all 5 evaluation methods and return detailed & aggregated metrics."""
    queries = eval_queries or DEFAULT_EVAL_QUERIES

    # Methods 1, 2, 3 & 4: Precision/Recall@K, MRR/NDCG@K, Hit Rate@K, and Ablation
    ablation_scores: Dict[str, Dict[str, float]] = {}
    for mode in ("dense", "bm25", "hybrid"):
        ablation_scores[mode] = _evaluate_mode(retriever, queries, k=k, mode=mode)

    hybrid_metrics = ablation_scores["hybrid"]

    # Method 5: Semantic Alignment (Top-1 Cosine) & Keyword Groundedness
    top1_cosines: List[float] = []
    term_coverages: List[float] = []
    per_query_rows: List[Dict[str, object]] = []

    for idx, eq in enumerate(queries, start=1):
        results = retriever.search(eq.query, top_k=k, mode="hybrid")
        ret_pages = [r.page_number for r in results]

        if results:
            top1 = results[0]
            embs = model.encode(
                [eq.query, top1.text], normalize_embeddings=True, show_progress_bar=False
            )
            cos_sim = float(np.dot(embs[0], embs[1]))
            combined_text = " ".join(r.text.lower() for r in results)
        else:
            cos_sim = 0.0
            combined_text = ""

        matched_terms = sum(
            1 for term in eq.expected_terms if term.lower() in combined_text
        )
        term_cov = matched_terms / max(len(eq.expected_terms), 1)

        top1_cosines.append(cos_sim)
        term_coverages.append(term_cov)

        first_hit_rank = next(
            (r.rank for r in results if r.page_number in eq.relevant_pages), None
        )
        per_query_rows.append(
            {
                "id": f"Q{idx}",
                "expected_pages": sorted(eq.relevant_pages),
                "retrieved_pages": ret_pages,
                "first_hit_rank": first_hit_rank if first_hit_rank else "-",
                "ndcg": _ndcg_at_k(ret_pages, eq.relevant_pages, k),
                "top1_cosine": cos_sim,
                "term_cov": term_cov,
            }
        )

    return EvaluationSummary(
        k=k,
        num_queries=len(queries),
        precision_at_k=hybrid_metrics["precision"],
        recall_at_k=hybrid_metrics["recall"],
        mrr=hybrid_metrics["mrr"],
        ndcg_at_k=hybrid_metrics["ndcg"],
        hit_rate_at_k=hybrid_metrics["hit_rate"],
        ablation_scores=ablation_scores,
        mean_top1_cosine=float(np.mean(top1_cosines)),
        mean_term_coverage=float(np.mean(term_coverages)),
        per_query_rows=per_query_rows,
    )
