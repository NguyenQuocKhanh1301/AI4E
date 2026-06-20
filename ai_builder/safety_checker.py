from __future__ import annotations

from dataclasses import dataclass

from .output_parser import ParsedAnswer


@dataclass(slots=True)
class SafetyResult:
    safe: bool
    warnings: list[str]


def check_answer(answer: ParsedAnswer, context_count: int) -> SafetyResult:
    warnings: list[str] = []
    if not answer.answer:
        warnings.append("empty_answer")
    if context_count == 0:
        warnings.append("no_legal_context")
    if any(number < 1 or number > context_count for number in answer.citation_numbers):
        warnings.append("unknown_citation")
    if context_count and not answer.citation_numbers:
        warnings.append("answer_has_no_citation")
    return SafetyResult(safe=not {"empty_answer", "no_legal_context", "unknown_citation"}.intersection(warnings), warnings=warnings)
