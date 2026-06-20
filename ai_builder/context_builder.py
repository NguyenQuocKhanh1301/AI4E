from __future__ import annotations

from typing import Any


def build_legal_context(contexts: list[dict[str, Any]], max_chars: int = 12000) -> str:
    blocks: list[str] = []
    used = 0
    for rank, row in enumerate(contexts, start=1):
        metadata = row.get("metadata") or {}
        citation = row.get("citation") or metadata.get("doc_number") or row.get("chunk_id") or f"Nguồn {rank}"
        url = metadata.get("url") or ""
        block = f"[{rank}] {citation}\n{row.get('text', '')}"
        if url:
            block += f"\nNguồn: {url}"
        if used + len(block) > max_chars:
            remaining = max_chars - used
            if remaining > 200:
                blocks.append(block[:remaining].rstrip() + "...")
            break
        blocks.append(block)
        used += len(block) + 2
    return "\n\n".join(blocks)
