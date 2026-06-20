from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(slots=True)
class ParsedAnswer:
    answer: str
    citation_numbers: list[int] = field(default_factory=list)


def parse_answer(text: str) -> ParsedAnswer:
    answer = (text or "").strip()
    citations = sorted({int(value) for value in re.findall(r"\[(\d+)\]", answer)})
    return ParsedAnswer(answer=answer, citation_numbers=citations)
