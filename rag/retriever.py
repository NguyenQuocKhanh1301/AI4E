"""Compatibility exports for sparse and hybrid retrieval."""

from r2ai_retriever.bm25 import BM25Index, build_bm25_from_jsonl
from r2ai_retriever.hybrid import HybridRetriever, legal_rerank, rrf_merge

__all__ = ["BM25Index", "HybridRetriever", "build_bm25_from_jsonl", "legal_rerank", "rrf_merge"]
