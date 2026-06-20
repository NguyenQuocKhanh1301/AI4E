from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .bm25 import BM25Index
from .effective_policy import filter_effective_documents, is_fully_expired, is_partially_expired
from .text import tokenize


def rrf_merge(result_sets: list[list[dict[str, Any]]], k: int = 60, top_k: int = 10) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    docs: dict[str, dict[str, Any]] = {}
    for results in result_sets:
        for rank, doc in enumerate(results, start=1):
            chunk_id = doc["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            docs.setdefault(chunk_id, doc)
    ranked_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
    out = []
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        doc = dict(docs[chunk_id])
        doc["rank"] = rank
        doc["rrf_score"] = scores[chunk_id]
        out.append(doc)
    return out


def legal_rerank(query: str, results: list[dict[str, Any]], top_k: int = 10) -> list[dict[str, Any]]:
    query_tokens = set(tokenize(query))
    boosted = []
    for doc in results:
        meta = doc.get("metadata") or {}
        text_tokens = set(tokenize(doc.get("text", "")))
        overlap = len(query_tokens & text_tokens) / max(len(query_tokens), 1)
        effective_boost = 0.08 if "còn hiệu lực" in (meta.get("effective_status") or "").lower() else 0.0
        expiry_penalty = -1.0 if is_fully_expired(meta.get("effective_status")) else (-0.03 if is_partially_expired(meta.get("effective_status")) else 0.0)
        article_boost = 0.04 if meta.get("article") else 0.0
        doc_type = (meta.get("doc_type") or "").lower()
        type_boost = 0.03 if any(x in doc_type for x in ["luật", "nghị định", "thông tư"]) else 0.0
        score = float(doc.get("score") or doc.get("rrf_score") or 0.0) + overlap + effective_boost + expiry_penalty + article_boost + type_boost
        row = dict(doc)
        row["rerank_score"] = score
        boosted.append(row)
    boosted.sort(key=lambda row: row["rerank_score"], reverse=True)
    for rank, row in enumerate(boosted[:top_k], start=1):
        row["rank"] = rank
    return boosted[:top_k]


class HybridRetriever:
    def __init__(
        self,
        bm25: BM25Index,
        dense_search: Callable[[str, int], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.bm25 = bm25
        self.dense_search = dense_search

    @classmethod
    def from_bm25_dir(
        cls,
        index_dir: str,
        dense_search: Callable[[str, int], list[dict[str, Any]]] | None = None,
    ) -> "HybridRetriever":
        return cls(BM25Index.load(index_dir), dense_search=dense_search)

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int = 50,
        include_expired: bool | None = None,
    ) -> list[dict[str, Any]]:
        bm25_results = self.bm25.search(query, top_k=candidate_k)
        if not self.dense_search:
            candidates = filter_effective_documents(query, bm25_results, include_expired)
            return legal_rerank(query, candidates, top_k=top_k)
        dense_results = self.dense_search(query, candidate_k)
        merged = rrf_merge([bm25_results, dense_results], top_k=candidate_k)
        candidates = filter_effective_documents(query, merged, include_expired)
        return legal_rerank(query, candidates, top_k=top_k)
