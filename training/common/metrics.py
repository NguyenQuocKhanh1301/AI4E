from __future__ import annotations


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for rank, value in enumerate(ranked, start=1):
        if value in relevant:
            return 1.0 / rank
    return 0.0


def citation_coverage(answer: str) -> float:
    sentences = [value.strip() for value in answer.replace("!", ".").replace("?", ".").split(".") if value.strip()]
    if not sentences:
        return 0.0
    cited = sum(1 for sentence in sentences if "[" in sentence and "]" in sentence)
    return cited / len(sentences)
