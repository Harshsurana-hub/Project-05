"""Main CLI orchestrator for the Image-Based PDF RAG & Hybrid Search pipeline."""

from __future__ import annotations

import argparse
import importlib.metadata
import platform
from datetime import datetime
from pathlib import Path
from typing import List

import pytesseract
from sentence_transformers import SentenceTransformer
from tabulate import tabulate

from chunker import semantic_chunk_pages
from config import PipelineConfig
from evaluate import run_five_method_evaluation
from generate_sample_pdf import generate_scanned_pdf
from hybrid_search import HybridRetriever
from ocr_extractor import extract_pdf_pages
from text_cleaner import clean_extracted_pages
from vector_store import embed_chunks, store_in_chromadb


def _banner(title: str, width: int = 78) -> None:
    print("\n" + "=" * width)
    print(f" {title}")
    print("=" * width)


def _pkg_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _tesseract_version() -> str:
    try:
        return f"Tesseract {pytesseract.get_tesseract_version()}"
    except Exception as exc:
        return f"Tesseract (unavailable: {exc})"


def print_step_0(cfg: PipelineConfig, pdf_path: Path, start_ts: datetime) -> None:
    _banner("STEP 0: RUN INFO", cfg.line_width)
    rows = [
        ["Student / Team", cfg.student_or_team],
        ["Document", str(pdf_path)],
        ["Python Version", platform.python_version()],
        [
            "Key Libraries",
            (
                f"pymupdf=={_pkg_version('PyMuPDF')}, "
                f"pytesseract=={_pkg_version('pytesseract')}, "
                f"sentence-transformers=={_pkg_version('sentence-transformers')}, "
                f"chromadb=={_pkg_version('chromadb')}, "
                f"rank-bm25=={_pkg_version('rank-bm25')}"
            ),
        ],
        ["OCR Engine", _tesseract_version()],
        ["LLM Status", cfg.llm_status],
        ["Run Start Timestamp", start_ts.strftime("%Y-%m-%d %H:%M:%S")],
    ]
    print(tabulate(rows, tablefmt="plain"))


def run_pipeline(
    pdf_path: Path,
    student_or_team: str,
    top_k: int,
    generate_sample: bool = True,
) -> None:
    cfg = PipelineConfig(student_or_team=student_or_team, top_k=top_k)
    start_ts = datetime.now()

    if generate_sample and not pdf_path.exists():
        generate_scanned_pdf(pdf_path)

    # Step 0: Run Info
    print_step_0(cfg, pdf_path, start_ts)

    # Step 1: Load & Extract (Image to Text)
    _banner("STEP 1: LOAD & EXTRACT (IMAGE TO TEXT)", cfg.line_width)
    pages = extract_pdf_pages(pdf_path, dpi=cfg.ocr_dpi, lang=cfg.ocr_lang)
    page_table = [
        [p.page_number, p.text_layer_chars, p.image_count, p.ocr_chars, p.method]
        for p in pages
    ]
    print(
        tabulate(
            page_table,
            headers=["Page", "Text layer chars", "Images", "OCR chars", "Method"],
            tablefmt="github",
        )
    )
    total_extracted_chars = sum(p.ocr_chars + p.text_layer_chars for p in pages)
    print(f"\nTotal extracted pages : {len(pages)}")
    print(f"Total character count : {total_extracted_chars:,}")

    # Step 2: Clean (5 exact steps)
    _banner("STEP 2: CLEAN (5-STAGE TEXT CLEANING)", cfg.line_width)
    clean_report = clean_extracted_pages(
        pages,
        header_patterns=cfg.header_patterns,
        footer_patterns=cfg.footer_patterns,
    )
    clean_rows = [[step, count] for step, count in clean_report.step_counts.items()]
    print(
        tabulate(
            clean_rows,
            headers=["Cleaning Step", "Items / Chars Affected"],
            tablefmt="github",
        )
    )
    reduction_pct = (
        (clean_report.chars_before - clean_report.chars_after)
        / max(clean_report.chars_before, 1)
        * 100.0
    )
    print(f"\nCharacters BEFORE cleaning : {clean_report.chars_before:,}")
    print(f"Characters AFTER cleaning  : {clean_report.chars_after:,} (-{reduction_pct:.1f}%)")
    print("\nSample BEFORE snippet:")
    print("-" * 40)
    print(clean_report.before_snippet.replace("\n", " "))
    print("-" * 40)

    # Load embedding model once for Step 3, Step 4, Step 6, and Step 7
    model = SentenceTransformer(cfg.embedding_model_name)

    # Step 3: Semantic Chunking
    _banner("STEP 3: SEMANTIC CHUNKING", cfg.line_width)
    chunks = semantic_chunk_pages(
        clean_report.cleaned_pages,
        model=model,
        max_chunk_chars=cfg.max_chunk_chars,
        min_chunk_chars=cfg.min_chunk_chars,
        similarity_threshold=cfg.similarity_threshold,
    )
    lengths = [c.char_count for c in chunks]
    avg_len = sum(lengths) / max(len(lengths), 1)
    print(f"Total semantic chunks : {len(chunks)}")
    print(
        f"Chunk char stats      : avg={avg_len:.1f}, min={min(lengths, default=0)}, "
        f"max={max(lengths, default=0)}"
    )
    sample_chunks = [
        [
            c.chunk_id,
            c.page_number,
            c.section_title[:34],
            c.char_count,
            c.text[:55].replace("\n", " ") + "...",
        ]
        for c in chunks[:5]
    ]
    print("\nSample Chunks (first 5):")
    print(
        tabulate(
            sample_chunks,
            headers=["Chunk ID", "Page", "Section", "Chars", "Preview"],
            tablefmt="github",
        )
    )

    # Step 4: Embeddings
    _banner("STEP 4: EMBEDDINGS", cfg.line_width)
    embeddings, emb_stats = embed_chunks(chunks, model=model, model_name=cfg.embedding_model_name)
    print(f"Embedding Model   : {emb_stats.model_name}")
    print(f"Vector Dimension  : {emb_stats.embedding_dim}")
    print(f"Vectors Generated : {emb_stats.num_chunks}")
    print(f"Encoding Time     : {emb_stats.elapsed_seconds:.3f}s")

    # Step 5: ChromaDB
    _banner("STEP 5: CHROMADB VECTOR STORE", cfg.line_width)
    collection, store_stats = store_in_chromadb(
        chunks=chunks,
        embeddings=embeddings,
        persist_dir=cfg.chroma_persist_dir,
        collection_name=cfg.collection_name,
    )
    print(f"Collection Name   : {store_stats.collection_name}")
    print(f"Persist Directory : {store_stats.persist_dir}")
    print(f"Stored Documents  : {store_stats.stored_count}")
    print(f"Distance Metric   : {store_stats.distance_metric}")

    # Step 6: Hybrid Search (RAG Retrieval)
    _banner("STEP 6: HYBRID SEARCH (CHROMADB + BM25 RRF)", cfg.line_width)
    retriever = HybridRetriever(
        chunks=chunks,
        collection=collection,
        model=model,
        rrf_k=cfg.rrf_k,
        dense_weight=cfg.dense_weight,
        bm25_weight=cfg.bm25_weight,
    )
    sample_queries: List[str] = [
        "Why render scanned PDF pages at 300 DPI for Tesseract OCR?",
        "How does Reciprocal Rank Fusion combine ChromaDB and BM25Okapi?",
        "What privacy benefits come from running OCR and ChromaDB locally?",
    ]
    for q_idx, query in enumerate(sample_queries, start=1):
        print(f"\n[Query {q_idx}] {query}")
        results = retriever.search(query, top_k=cfg.top_k, mode="hybrid")
        for res in results:
            snippet = res.text[:160].replace("\n", " ")
            print(
                f"  Rank {res.rank} | Page {res.page_number:02d} | {res.chunk_id} | "
                f"Hybrid={res.hybrid_score:.4f} (Dense={res.dense_score:.3f}, "
                f"BM25={res.bm25_score:.3f})"
            )
            print(f"         \"{snippet}...\"")

    # Step 7: Evaluation (5 Methods)
    _banner("STEP 7: EVALUATION (5 METHODS)", cfg.line_width)
    eval_summary = run_five_method_evaluation(
        retriever=retriever, model=model, k=cfg.top_k
    )

    methods_table = [
        [
            "1. Precision@K & Recall@K",
            f"Precision@{eval_summary.k}={eval_summary.precision_at_k:.4f}, "
            f"Recall@{eval_summary.k}={eval_summary.recall_at_k:.4f}",
        ],
        [
            "2. MRR & NDCG@K",
            f"MRR={eval_summary.mrr:.4f}, NDCG@{eval_summary.k}={eval_summary.ndcg_at_k:.4f}",
        ],
        [
            "3. Hit Rate@K (Top-K Accuracy)",
            f"HitRate@{eval_summary.k}={eval_summary.hit_rate_at_k:.4f}",
        ],
        [
            "4. Ablation (Dense / BM25 / Hybrid MRR)",
            f"Dense={eval_summary.ablation_scores['dense']['mrr']:.4f} | "
            f"BM25={eval_summary.ablation_scores['bm25']['mrr']:.4f} | "
            f"Hybrid={eval_summary.ablation_scores['hybrid']['mrr']:.4f}",
        ],
        [
            "5. Semantic Alignment & Term Coverage",
            f"Top-1 Cosine={eval_summary.mean_top1_cosine:.4f}, "
            f"Term Coverage={eval_summary.mean_term_coverage:.4f}",
        ],
    ]
    print(tabulate(methods_table, headers=["Evaluation Method", "Score / Result"], tablefmt="github"))

    print("\nAblation Breakdown (K={}):".format(eval_summary.k))
    ablation_rows = [
        [
            mode.upper(),
            f"{scores['precision']:.4f}",
            f"{scores['recall']:.4f}",
            f"{scores['mrr']:.4f}",
            f"{scores['ndcg']:.4f}",
            f"{scores['hit_rate']:.4f}",
        ]
        for mode, scores in eval_summary.ablation_scores.items()
    ]
    print(
        tabulate(
            ablation_rows,
            headers=["Mode", f"P@{eval_summary.k}", f"R@{eval_summary.k}", "MRR", f"NDCG@{eval_summary.k}", f"Hit@{eval_summary.k}"],
            tablefmt="github",
        )
    )

    print("\nPer-Query Evaluation Details:")
    pq_rows = [
        [
            r["id"],
            r["expected_pages"],
            r["retrieved_pages"],
            r["first_hit_rank"],
            f"{r['ndcg']:.3f}",
            f"{r['top1_cosine']:.3f}",
            f"{r['term_cov']:.2f}",
        ]
        for r in eval_summary.per_query_rows
    ]
    print(
        tabulate(
            pq_rows,
            headers=["Query", "Expected Pages", "Retrieved Pages", "Hit Rank", "NDCG", "Top1 Cos", "Term Cov"],
            tablefmt="github",
        )
    )
    print("\nPipeline completed successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Image-Based PDF RAG & Hybrid Search Pipeline"
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("data/sample_scanned_report.pdf"),
        help="Path to the scanned/image-based PDF (auto-generates 12-page sample if missing).",
    )
    parser.add_argument(
        "--team",
        type=str,
        default="Project-05 RAG Team",
        help="Student or team name displayed in Step 0 Run Info.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top passages to retrieve per query.",
    )
    parser.add_argument(
        "--regenerate-sample",
        action="store_true",
        help="Force regeneration of the 12-page sample scanned PDF.",
    )
    args = parser.parse_args()

    if args.regenerate_sample:
        generate_scanned_pdf(args.pdf)

    run_pipeline(
        pdf_path=args.pdf,
        student_or_team=args.team,
        top_k=args.top_k,
        generate_sample=True,
    )


if __name__ == "__main__":
    main()
