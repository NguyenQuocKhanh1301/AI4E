from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .content_quality import assess_content_html, normalized_doc_number
from .io_utils import read_json, write_json


def _norm_doc_number(value: str | None) -> str:
    return normalized_doc_number(value)


def _content_status(detail: dict[str, Any]) -> tuple[str, int, int, dict[str, Any]]:
    html = str((detail.get("noi_dung") or {}).get("content_html") or "")
    content_length = len(html)
    props = detail.get("thuoc_tinh") or {}
    expected_number = props.get("so_hieu") or (detail.get("crawler_seed") or {}).get("doc_number")
    assessment = assess_content_html(html, expected_number)
    status = "content" if assessment.valid else "needs_text"
    return status, content_length, assessment.text_length, {
        "article_count": assessment.article_count,
        "junk_markers": list(assessment.junk_markers),
        "quality_reasons": list(assessment.reasons),
    }


def audit_detail_dir(detail_dir: str, out_path: str | None = None, seed_path: str | None = None) -> dict[str, Any]:
    paths = sorted(Path(detail_dir).glob("*.json"))
    allowed_numbers: set[str] | None = None
    if seed_path:
        seeds = read_json(seed_path)
        allowed_numbers = {_norm_doc_number(seed.get("doc_number")) for seed in seeds}
    by_topic: dict[str, Counter[str]] = defaultdict(Counter)
    missing_content = []
    source_mismatches = []
    orphan_details = []
    rows = []
    for path in paths:
        detail = read_json(path)
        props = detail.get("thuoc_tinh") or {}
        seed = detail.get("crawler_seed") or {}
        doc_number = props.get("so_hieu") or seed.get("doc_number") or ""
        seed_number = seed.get("doc_number") or ""
        if allowed_numbers is not None and _norm_doc_number(doc_number) not in allowed_numbers:
            orphan_details.append(
                {
                    "path": str(path),
                    "seed_doc_number": seed_number,
                    "actual_doc_number": doc_number,
                    "title": props.get("ten_van_ban") or "",
                }
            )
            continue
        if seed_number and _norm_doc_number(doc_number) != _norm_doc_number(seed_number):
            source_mismatches.append(
                {
                    "path": str(path),
                    "seed_doc_number": seed_number,
                    "actual_doc_number": doc_number,
                    "title": props.get("ten_van_ban") or "",
                }
            )
        topic = seed.get("topic") or "unknown"
        status, content_length, text_length, quality = _content_status(detail)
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
            **quality,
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
        "source_mismatches": source_mismatches,
        "orphan_details": orphan_details,
    }
    if out_path:
        write_json(out_path, summary)
    return summary
