from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import re
from typing import Any

from .io_utils import read_json, write_json
from .text import normalize_text


def _norm_doc_number(value: str | None) -> str:
    return normalize_text(value or "").lower().replace(" ", "")


def _content_status(detail: dict[str, Any]) -> tuple[str, int, int]:
    html = str((detail.get("noi_dung") or {}).get("content_html") or "")
    text = normalize_text(re.sub(r"<[^>]+>", " ", html))
    content_length = len(html)
    text_length = len(text)
    has_article = bool(re.search(r"\b(?:Điều|\u0110i\u1ec1u)\s+\d+", text, flags=re.IGNORECASE))
    has_provision_class = "prov-article" in html or "prov-content" in html
    if text_length >= 500 and (has_article or has_provision_class or text_length >= 5000):
        return "content", content_length, text_length
    return "needs_text", content_length, text_length


def audit_detail_dir(detail_dir: str, out_path: str | None = None, seed_path: str | None = None) -> dict[str, Any]:
    paths = sorted(Path(detail_dir).glob("*.json"))
    allowed_numbers: set[str] | None = None
    if seed_path:
        seeds = read_json(seed_path)
        allowed_numbers = {_norm_doc_number(seed.get("doc_number")) for seed in seeds}
    by_topic: dict[str, Counter[str]] = defaultdict(Counter)
    missing_content = []
    rows = []
    for path in paths:
        detail = read_json(path)
        props = detail.get("thuoc_tinh") or {}
        seed = detail.get("crawler_seed") or {}
        doc_number = props.get("so_hieu") or seed.get("doc_number") or ""
        if allowed_numbers is not None and _norm_doc_number(doc_number) not in allowed_numbers:
            continue
        topic = seed.get("topic") or "unknown"
        status, content_length, text_length = _content_status(detail)
        files_count = len(detail.get("files_dinh_kem") or [])
        by_topic[topic][status] += 1
        by_topic[topic]["total"] += 1
        row = {
            "path": str(path),
            "topic": topic,
            "doc_number": doc_number,
            "title": props.get("ten_van_ban") or seed.get("title") or "",
            "content_length": content_length,
            "text_length": text_length,
            "files_count": files_count,
            "status": status,
        }
        rows.append(row)
        if status == "needs_text":
            missing_content.append(row)

    summary = {
        "detail_dir": detail_dir,
        "total": len(rows),
        "content_ready": sum(1 for row in rows if row["status"] == "content"),
        "needs_text": len(missing_content),
        "by_topic": {topic: dict(counter) for topic, counter in sorted(by_topic.items())},
        "missing_content": missing_content,
    }
    if out_path:
        write_json(out_path, summary)
    return summary
