from __future__ import annotations

from typing import Any


def prepare_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs = []
    for row in rows:
        question = str(row.get("question") or "")
        for context in row.get("contexts") or []:
            pairs.append(
                {
                    "query": question,
                    "document": str(context.get("text") or ""),
                    "label": float(context.get("label", context.get("relevant", 0))),
                }
            )
    return pairs
