from __future__ import annotations

import glob
from pathlib import Path

from .io_utils import read_json, write_jsonl
from .law_parser import parse_articles, split_article_to_units
from .schema import LegalChunk, LegalMetadata
from .text import normalize_text


def _date_only(value: str | None) -> str | None:
    if not value:
        return None
    return str(value).split("T", 1)[0]


def _relation_summary(detail: dict) -> dict[str, list[str]]:
    summary = {"amends": [], "replaces": [], "based_on": []}
    for item in (detail.get("luoc_do") or {}).get("van_ban_duoc_tac_dong") or []:
        relation = (item.get("quan_he") or "").lower()
        doc_id = str(item.get("id") or "")
        if not doc_id:
            continue
        if "sửa" in relation or "bổ sung" in relation:
            summary["amends"].append(doc_id)
        elif "bãi bỏ" in relation or "thay thế" in relation:
            summary["replaces"].append(doc_id)
        elif "căn cứ" in relation:
            summary["based_on"].append(doc_id)
    return summary


def _source_name(url: str | None) -> str:
    if not url:
        return "local"
    if "vbpl.vn" in url:
        return "vbpl.vn"
    if "thuvienphapluat" in url:
        return "thuvienphapluat.vn"
    return "local"


def _citation(props: dict, article: str | None, clause: str | None, point: str | None) -> str:
    parts = [props.get("so_hieu") or props.get("ten_van_ban") or "Văn bản"]
    if article:
        parts.append(f"Điều {article}")
    if clause:
        parts.append(f"khoản {clause}")
    if point:
        parts.append(f"điểm {point}")
    return ", ".join(parts)


def chunks_from_detail(detail: dict) -> list[LegalChunk]:
    props = detail.get("thuoc_tinh") or {}
    doc_id = str(detail.get("doc_id") or props.get("id") or "")
    content_html = (detail.get("noi_dung") or {}).get("content_html") or ""
    header = normalize_text(f"{props.get('so_hieu', '')}\n{props.get('ten_van_ban', '')}")
    chunks: list[LegalChunk] = []

    for article in parse_articles(content_html):
        for unit in split_article_to_units(article):
            article_no = unit.get("article")
            clause = unit.get("clause")
            point = unit.get("point")
            path = ["Văn bản"]
            if article.chapter:
                path.append(article.chapter)
            if article.section:
                path.append(article.section)
            if article_no:
                path.append(f"Điều {article_no}")
            if clause:
                path.append(f"Khoản {clause}")
            if point:
                path.append(f"Điểm {point}")
            suffix = f"dieu:{article_no or 'x'}"
            if clause:
                suffix += f":khoan:{clause}"
            if point:
                suffix += f":diem:{point}"
            chunk_id = f"vbpl:{doc_id}:{suffix}"
            text = normalize_text(f"{header}\n{unit['text']}")
            meta = LegalMetadata(
                source=_source_name(props.get("url_chi_tiet")),
                doc_id=doc_id,
                url=props.get("url_chi_tiet"),
                doc_number=props.get("so_hieu") or "",
                doc_title=props.get("ten_van_ban") or "",
                doc_type=props.get("loai_van_ban") or "",
                issuing_agency=props.get("co_quan_ban_hanh") or "",
                issued_date=_date_only(props.get("ngay_ban_hanh")),
                effective_from=_date_only(props.get("hieu_luc_tu")),
                effective_to=_date_only(props.get("hieu_luc_den")),
                effective_status=props.get("trang_thai_hieu_luc") or "",
                chapter=article.chapter,
                section=article.section,
                article=article_no,
                clause=clause,
                point=point,
                hierarchy_path=" > ".join(path),
                relation_summary=_relation_summary(detail),
                source_updated_at=props.get("ngay_cap_nhat"),
                crawled_at=detail.get("crawled_at"),
            )
            chunks.append(LegalChunk(chunk_id=chunk_id, text=text, citation=_citation(props, article_no, clause, point), metadata=meta))
    return chunks


def chunks_from_articles_dict(data: dict[str, str]) -> list[LegalChunk]:
    chunks: list[LegalChunk] = []
    for key, text in data.items():
        doc_id, _, article = key.partition("_")
        meta = LegalMetadata(source="articles.json", doc_id=doc_id, article=article or None, hierarchy_path=f"Văn bản > Điều {article}")
        chunks.append(LegalChunk(chunk_id=f"article:{key}", text=normalize_text(text), citation=f"{doc_id}, Điều {article}", metadata=meta))
    return chunks


def prepare_corpus(detail_dir: str | None, articles_json: str | None, out_path: str) -> int:
    all_chunks: list[LegalChunk] = []
    if detail_dir:
        for path in sorted(glob.glob(str(Path(detail_dir) / "*.json"))):
            all_chunks.extend(chunks_from_detail(read_json(path)))
    if articles_json:
        all_chunks.extend(chunks_from_articles_dict(read_json(articles_json)))
    seen: set[str] = set()
    deduped: list[LegalChunk] = []
    for chunk in all_chunks:
        if chunk.chunk_id not in seen:
            deduped.append(chunk)
            seen.add(chunk.chunk_id)
    write_jsonl(out_path, (chunk.to_dict() for chunk in deduped))
    return len(deduped)

