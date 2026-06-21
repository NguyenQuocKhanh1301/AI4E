"""
ai_builder/output_parser.py — Validate and parse Vietnamese Legal LLM output.

Public API:
    validate_legal_answer_format(answer)       -> dict
    extract_citations(answer)                  -> list[str]
    check_citations_in_context(answer, context) -> dict
    build_debug_log(question, context_chunks, answer) -> dict
"""

import json
import re
from typing import Any, Dict, List, Optional

# The four required sections in required order
REQUIRED_SECTIONS: List[str] = ["Cảnh báo", "Căn cứ", "Phân tích", "Kết luận"]

_SECTION_PATTERN = re.compile(
    r"\[(" + "|".join(re.escape(s) for s in REQUIRED_SECTIONS) + r")\]",
    re.IGNORECASE | re.UNICODE,
)

# Vietnamese legal citation regexes
_ARTICLE_RE = re.compile(r"\b[Đđ]iều\s+\d+[a-zA-Z]?", re.UNICODE)
_CLAUSE_RE = re.compile(r"\b[Kk]hoản\s+\d+", re.UNICODE)
_POINT_RE = re.compile(r"\b[Đđ]iểm\s+[a-zđ](?!\w)", re.UNICODE)
_DOC_RE = re.compile(
    r"""
    (?:
        (?:Luật|Bộ\s+luật|Pháp\s+lệnh)\s+[\w\s]+?\s+\d{4}(?=[\s,;.\-\]]|$)
      | Nghị\s+định\s+\d+/\d{4}/NĐ-CP
      | Thông\s+tư\s+\d+/\d{4}/TT-[A-ZĐÀÁẢÃẠÂẦẤẨẪẬĂẰẮẲẴẶÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ-]+
      | Nghị\s+quyết\s+\d+/\d{4}/[A-Z-]+
      | Quyết\s+định\s+\d+/\d{4}/QĐ-[A-Z-]+
      | Chỉ\s+thị\s+\d+/\d{4}/CT-[A-Z-]+
    )
    """,
    re.VERBOSE | re.UNICODE,
)

_DEBUG_RE = re.compile(r"<debug>(.*?)</debug>", re.DOTALL)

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


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_legal_answer_format(answer: str) -> Dict[str, Any]:
    """
    Verify that the answer contains exactly the 4 required sections in order.

    Returns:
        valid          — True only if no errors detected
        found_sections — sections found, in document order (may contain dupes)
        missing        — required sections absent from the answer
        duplicated     — sections that appear more than once
        wrong_order    — True if unique sections are not in the required order
        errors         — human-readable error messages
    """
    raw_matches = _SECTION_PATTERN.findall(answer)
    found = [_normalise_section(m) for m in raw_matches]

    missing = [s for s in REQUIRED_SECTIONS if s not in found]
    duplicated = [s for s in REQUIRED_SECTIONS if found.count(s) > 1]

    # First-occurrence order of unique sections
    seen: dict = {}
    found_unique = []
    for s in found:
        if s not in seen:
            seen[s] = True
            found_unique.append(s)

    correct_order = [s for s in REQUIRED_SECTIONS if s in seen]
    wrong_order = found_unique != correct_order

    errors: List[str] = []
    if missing:
        errors.append(f"Thiếu phần: {missing}")
    if duplicated:
        errors.append(f"Lặp phần: {duplicated}")
    if wrong_order and not missing:
        errors.append(
            f"Sai thứ tự phần: tìm thấy {found_unique}, cần {REQUIRED_SECTIONS}"
        )

    return {
        "valid": len(errors) == 0,
        "found_sections": found,
        "missing": missing,
        "duplicated": duplicated,
        "wrong_order": wrong_order,
        "errors": errors,
    }


def extract_citations(answer: str) -> List[str]:
    """
    Extract all legal citations from the answer.

    The <debug> block is stripped first so its content is not counted
    as part of the answer's citations.

    Returns a deduplicated list in first-occurrence order.
    """
    clean = _strip_debug(answer)
    candidates = (
        _ARTICLE_RE.findall(clean)
        + _CLAUSE_RE.findall(clean)
        + _POINT_RE.findall(clean)
        + _DOC_RE.findall(clean)
    )
    seen: dict = {}
    unique: List[str] = []
    for c in candidates:
        c = c.strip()
        if c and c not in seen:
            seen[c] = True
            unique.append(c)
    return unique


def check_citations_in_context(answer: str, context: str) -> Dict[str, Any]:
    """
    For every citation found in the answer, check that it appears in the context.

    Returns:
        all_grounded True only when every citation is found in context
        grounded     citations that appear in context
        ungrounded   citations absent from context (hallucination candidates)
    """
    citations = extract_citations(answer)
    grounded: List[str] = []
    ungrounded: List[str] = []
    ctx_lower = context.lower()
    for cite in citations:
        if cite.lower() in ctx_lower:
            grounded.append(cite)
        else:
            ungrounded.append(cite)
    return {
        "all_grounded": len(ungrounded) == 0,
        "grounded": grounded,
        "ungrounded": ungrounded,
    }


def build_debug_log(
    question: str,
    context_chunks: List[Any],
    answer: str,
) -> Dict[str, Any]:
    """
    Build a developer debug log from the question, retrieved context chunks,
    and the model's raw output.

    If the model emitted an embedded <debug> block, its fields take priority.
    Otherwise, fields are inferred from the answer and context.

    Args:
        question         the user's legal question (for reference)
        context_chunks   list of dicts with at least "id" and "text" keys,
                          or plain strings
        answer           raw model output (may contain <debug> block)

    Returns a dict with:
        used_context_ids, cited_articles, missing_information,
        confidence, refusal_reason, hallucination_check, format_valid, format_errors
    """
    embedded = _parse_debug_block(answer)

    context_text = "\n".join(
        c.get("text", "") if isinstance(c, dict) else str(c)
        for c in context_chunks
    )

    citations = extract_citations(answer)
    grounding = check_citations_in_context(answer, context_text)
    fmt = validate_legal_answer_format(answer)

    used_ids = (
        embedded.get("used_context_ids")
        if embedded
        else _infer_used_ids(citations, context_chunks)
    )
    refusal = (
        embedded.get("refusal_reason")
        if embedded
        else _detect_refusal(answer)
    )
    confidence = (
        embedded.get("confidence")
        if embedded
        else _estimate_confidence(grounding, fmt)
    )
    missing = (
        embedded.get("missing_information", "")
        if embedded
        else ("" if grounding["all_grounded"] else "Có trích dẫn không tìm thấy trong CONTEXT")
    )

    return {
        "used_context_ids": used_ids or [],
        "cited_articles": citations,
        "missing_information": missing or "",
        "confidence": confidence or "low",
        "refusal_reason": refusal,
        "hallucination_check": grounding,
        "format_valid": fmt["valid"],
        "format_errors": fmt["errors"],
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _normalise_section(raw: str) -> str:
    mapping = {s.lower(): s for s in REQUIRED_SECTIONS}
    return mapping.get(raw.lower(), raw)


def _strip_debug(text: str) -> str:
    return _DEBUG_RE.sub("", text)


def _parse_debug_block(text: str) -> Optional[Dict[str, Any]]:
    m = _DEBUG_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(1).strip())
    except (json.JSONDecodeError, ValueError):
        return None


def _infer_used_ids(citations: List[str], context_chunks: List[Any]) -> List[str]:
    used: List[str] = []
    for chunk in context_chunks:
        if not isinstance(chunk, dict):
            continue
        chunk_text = chunk.get("text", "").lower()
        chunk_id = chunk.get("id") or chunk.get("chunk_id") or ""
        for cite in citations:
            if cite.lower() in chunk_text and chunk_id not in used:
                used.append(chunk_id)
                break
    return used


def _detect_refusal(answer: str) -> Optional[str]:
    clean = _strip_debug(answer).lower()
    for kw in _REFUSAL_KEYWORDS:
        if kw in clean:
            return kw
    return None


def _estimate_confidence(
    grounding: Dict[str, Any], fmt: Dict[str, Any]
) -> str:
    if not fmt["valid"]:
        return "low"
    if not grounding["all_grounded"]:
        return "low"
    if grounding["grounded"]:
        return "high"
    return "medium"
