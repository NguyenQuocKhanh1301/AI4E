from __future__ import annotations

from training.common.metrics import reciprocal_rank


def evaluate_rankings(rankings: list[tuple[list[str], set[str]]]) -> dict[str, float]:
    scores = [reciprocal_rank(ranked, relevant) for ranked, relevant in rankings]
    return {"mrr": sum(scores) / max(len(scores), 1), "queries": float(len(scores))}
