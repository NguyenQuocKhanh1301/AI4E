from __future__ import annotations

import re
from typing import Any

from .content_quality import normalized_doc_number


DOC_NUMBER_RE = re.compile(r"\b\d{1,4}/\d{4}/[A-ZĐ0-9-]+\b", re.IGNORECASE)
HISTORICAL_PHRASES = (
    "trước đây",
    "trước khi",
    "tại thời điểm",
    "thời kỳ",
    "giai đoạn",
    "đã hết hiệu lực",
    "quy định cũ",
    "văn bản cũ",
    "năm trước",
)


def is_historical_query(query: str) -> bool:
    lower = (query or "").lower()
    return any(phrase in lower for phrase in HISTORICAL_PHRASES)


def is_fully_expired(status: str | None) -> bool:
    return "hết hiệu lực toàn bộ" in (status or "").lower()


def is_partially_expired(status: str | None) -> bool:
    return "hết hiệu lực một phần" in (status or "").lower()


def filter_effective_documents(
    query: str,
    results: list[dict[str, Any]],
    include_expired: bool | None = None,
) -> list[dict[str, Any]]:
    if include_expired is True or (include_expired is None and is_historical_query(query)):
        return results
    explicit_numbers = {normalized_doc_number(value) for value in DOC_NUMBER_RE.findall(query or "")}
    filtered: list[dict[str, Any]] = []
    for row in results:
        metadata = row.get("metadata") or {}
        doc_number = normalized_doc_number(metadata.get("doc_number"))
        if is_fully_expired(metadata.get("effective_status")) and doc_number not in explicit_numbers:
            continue
        filtered.append(row)
    return filtered
