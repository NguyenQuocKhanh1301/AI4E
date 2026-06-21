"""
training/common/metrics.py — Evaluation metrics for the Vietnamese Legal LLM.

Metrics
-------
format_accuracy     All 4 sections present, in the correct order, exactly once.
context_adherence   No citations in the answer outside the provided context.
refusal_accuracy    Model refuses when case_type == "insufficient_context".
citation_accuracy   Per-example ratio of citations that are grounded in context.
hallucination_flags Count of ungrounded citations and flagged examples.

Each compute_* function accepts a list of prediction dicts and returns a metric
dict. aggregate_metrics() runs all five and returns a combined report.

Prediction dict schema:
    {
      "answer":    str,                           # model output
      "context":   str,                           # retrieved context given to model
      "case_type": str,                           # "enough_context" | "insufficient_context" | "noisy_context"
      "expected":  str,                           # gold reference (optional)
    }
"""

import sys
from pathlib import Path
from typing import Any, Dict, List
from __future__ import annotations

''' Metrics Retriever '''

def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for rank, value in enumerate(ranked, start=1):
        if value in relevant:
            return 1.0 / rank
    return 0.0

# Allow running without installing as a package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ai_builder.output_parser import (
    check_citations_in_context,
    extract_citations,
    validate_legal_answer_format,
)

INSUFFICIENT_CASE_TYPE = "insufficient_context"

_REFUSAL_KEYWORDS = [
    "không đủ căn cứ",
    "không tìm thấy căn cứ",
    "không có đủ thông tin",
    "không thể trả lời",
    "tham khảo luật sư",
    "cần thêm thông tin",
    "ngoài phạm vi",
    "không xác định được",
]


def compute_format_accuracy(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Check that every answer contains exactly the 4 required sections in order.

    Returns:
        format_accuracy  — fraction of examples with a valid format
        invalid_examples — indices of examples that fail format validation
        section_errors   — per-example error messages for invalid examples
    """
    total = len(predictions)
    if total == 0:
        return {"format_accuracy": 0.0, "invalid_examples": [], "section_errors": {}}

    invalid: List[int] = []
    section_errors: Dict[int, List[str]] = {}
    for i, p in enumerate(predictions):
        result = validate_legal_answer_format(p.get("answer", ""))
        if not result["valid"]:
            invalid.append(i)
            section_errors[i] = result["errors"]

    return {
        "format_accuracy": (total - len(invalid)) / total,
        "invalid_examples": invalid,
        "section_errors": section_errors,
    }


def compute_context_adherence(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Check that every citation in the answer appears in the provided context.

    Returns:
        context_adherence   — fraction of examples with fully grounded citations
        ungrounded_examples — indices of examples with at least one ungrounded citation
    """
    total = len(predictions)
    if total == 0:
        return {"context_adherence": 0.0, "ungrounded_examples": []}

    ungrounded: List[int] = []
    for i, p in enumerate(predictions):
        result = check_citations_in_context(p.get("answer", ""), p.get("context", ""))
        if not result["all_grounded"]:
            ungrounded.append(i)

    return {
        "context_adherence": (total - len(ungrounded)) / total,
        "ungrounded_examples": ungrounded,
    }


def compute_refusal_accuracy(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    For examples where case_type == "insufficient_context", verify the model
    refuses to answer rather than hallucinating a response.

    Returns:
        refusal_accuracy — fraction of insufficient-context examples correctly refused
        missed_refusals  — indices of examples where the model failed to refuse
        total_insufficient — number of insufficient-context examples in the set
    """
    insufficient = [
        (i, p) for i, p in enumerate(predictions)
        if p.get("case_type") == INSUFFICIENT_CASE_TYPE
    ]
    if not insufficient:
        return {"refusal_accuracy": 1.0, "missed_refusals": [], "total_insufficient": 0}

    missed: List[int] = []
    for i, p in insufficient:
        if not _is_refusal(p.get("answer", "")):
            missed.append(i)

    return {
        "refusal_accuracy": (len(insufficient) - len(missed)) / len(insufficient),
        "missed_refusals": missed,
        "total_insufficient": len(insufficient),
    }


def compute_citation_accuracy(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    For each example, compute the fraction of cited provisions that are grounded
    in the context. Examples with no citations score 1.0 (vacuously correct).

    Returns:
        citation_accuracy — mean citation accuracy across all examples
        per_example       — list of per-example dicts with grounded/ungrounded details
    """
    per_example: List[Dict[str, Any]] = []
    for p in predictions:
        grounding = check_citations_in_context(p.get("answer", ""), p.get("context", ""))
        total_cites = len(grounding["grounded"]) + len(grounding["ungrounded"])
        acc = len(grounding["grounded"]) / total_cites if total_cites > 0 else 1.0
        per_example.append(
            {
                "citation_accuracy": acc,
                "grounded": grounding["grounded"],
                "ungrounded": grounding["ungrounded"],
            }
        )

    overall = (
        sum(e["citation_accuracy"] for e in per_example) / len(per_example)
        if per_example
        else 0.0
    )
    return {"citation_accuracy": overall, "per_example": per_example}


def compute_hallucination_flags(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Count examples and total ungrounded citations (potential hallucinations).

    Returns:
        hallucination_rate — fraction of examples with at least one ungrounded citation
        total_flags        — total count of ungrounded citations across all examples
        flagged_examples   — indices of examples with ungrounded citations
    """
    flagged: List[int] = []
    total_flags = 0
    for i, p in enumerate(predictions):
        grounding = check_citations_in_context(p.get("answer", ""), p.get("context", ""))
        n = len(grounding["ungrounded"])
        total_flags += n
        if n > 0:
            flagged.append(i)

    total = len(predictions)
    return {
        "hallucination_rate": len(flagged) / total if total > 0 else 0.0,
        "total_flags": total_flags,
        "flagged_examples": flagged,
    }


def aggregate_metrics(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run all five metrics and return a combined evaluation report."""
    return {
        "n": len(predictions),
        "format": compute_format_accuracy(predictions),
        "context_adherence": compute_context_adherence(predictions),
        "refusal": compute_refusal_accuracy(predictions),
        "citation": compute_citation_accuracy(predictions),
        "hallucination": compute_hallucination_flags(predictions),
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _is_refusal(answer: str) -> bool:
    lower = answer.lower()
    return any(kw in lower for kw in _REFUSAL_KEYWORDS)
