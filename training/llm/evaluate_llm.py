from __future__ import annotations

from training.common.metrics import citation_coverage


def evaluate_answers(rows: list[dict]) -> dict[str, float]:
    scores = [citation_coverage(str(row.get("answer") or "")) for row in rows]
    return {"citation_coverage": sum(scores) / max(len(scores), 1), "answers": float(len(scores))}
