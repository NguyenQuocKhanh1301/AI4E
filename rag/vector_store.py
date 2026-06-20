"""Compatibility exports for the project's vector-store layer."""

from r2ai_retriever.dense_chroma import ChromaSearcher, build_chroma, search_chroma

__all__ = ["ChromaSearcher", "build_chroma", "search_chroma"]
