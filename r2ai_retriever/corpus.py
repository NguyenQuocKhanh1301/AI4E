from __future__ import annotations

import glob
import re
from pathlib import Path

from .content_quality import assess_content_html, normalized_doc_number
from .io_utils import read_json, write_jsonl
from .law_parser import ARTICLE_RE, parse_articles, split_article_to_units
from .manifest import write_corpus_manifest
from .schema import LegalChunk, LegalMetadata
from .text import normalize_text


DEFAULT_MIN_CHUNK_CHARS = 80
DEFAULT_MAX_CHUNK_CHARS = 1800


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
    if "vanban.chinhphu.vn" in url or "chinhphu.vn" in url:
        return "vanban.chinhphu.vn"
    return "local"


def _split_text(text: str, max_chars: int) -> list[str]:
    text = normalize_text(text)
    if len(text) <= max_chars:
        return [text] if text else []
    atoms: list[str] = []
    for paragraph in text.splitlines():
        paragraph = normalize_text(paragraph)
        if not paragraph:
            continue
        sentences = re.split(r"(?<=[.;:!?])\s+", paragraph)
        for sentence in sentences:
            sentence = normalize_text(sentence)
            if len(sentence) <= max_chars:
                atoms.append(sentence)
                continue
            words = sentence.split()
            current: list[str] = []
            for word in words:
                if len(word) > max_chars:
                    if current:
                        atoms.append(" ".join(current))
                        current = []
                    atoms.extend(word[start : start + max_chars] for start in range(0, len(word), max_chars))
                    continue
                if current and len(" ".join([*current, word])) > max_chars:
                    atoms.append(" ".join(current))
                    current = [word]
                else:
                    current.append(word)
            if current:
                atoms.append(" ".join(current))

    chunks: list[str] = []
    current = ""
    for atom in atoms:
        candidate = f"{current}\n{atom}" if current else atom
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = atom
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def _citation(props: dict, article: str | None, clause: str | None, point: str | None) -> str:
    parts = [props.get("so_hieu") or props.get("ten_van_ban") or "Văn bản"]
    if article:
        parts.append(f"Điều {article}")
    if clause:
        parts.append(f"khoản {clause}")
    if point:
        parts.append(f"điểm {point}")
    return ", ".join(parts)


def chunks_from_detail(
    detail: dict,
    min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> list[LegalChunk]:
    props = detail.get("thuoc_tinh") or {}
    doc_id = str(detail.get("doc_id") or props.get("id") or "")
    content_html = (detail.get("noi_dung") or {}).get("content_html") or ""
    assessment = assess_content_html(content_html, props.get("so_hieu"))
    if not assessment.valid:
        return []
    header = normalize_text(f"{props.get('so_hieu', '')}\n{props.get('ten_van_ban', '')}")
    chunks: list[LegalChunk] = []

    for article in parse_articles(content_html):
        first_line = normalize_text(article.lines[0].splitlines()[0]) if article.lines else ""
        article_heading = first_line if ARTICLE_RE.match(first_line) else ""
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
            unit_text = normalize_text(str(unit["text"]))
            if article_heading and unit_text == article_heading:
                # A heading without any body is not a useful retrieval unit.
                continue
            context_lines = [header]
            if article_heading and not unit_text.startswith(article_heading):
                context_lines.append(article_heading)
            if clause and point:
                context_lines.append(f"Khoản {clause}")
            context = normalize_text("\n".join(context_lines))
            max_context = max_chunk_chars - 201
            if len(context) > max_context:
                context = context[:max_context].rsplit(" ", 1)[0].rstrip() + "..."
            available = max_chunk_chars - len(context) - 1
            parts = _split_text(unit_text, available)
            for part_idx, part in enumerate(parts, start=1):
                text = normalize_text(f"{context}\n{part}")
                part_id = chunk_id if len(parts) == 1 else f"{chunk_id}:part:{part_idx}"
                # Keep short but substantive legal provisions; the minimum is a
                # quality target, while dropping them would lose legal meaning.
                if len(text) < min_chunk_chars and not re.search(r"\w", part):
                    continue
                chunks.append(
                    LegalChunk(
                        chunk_id=part_id,
                        text=text,
                        citation=_citation(props, article_no, clause, point),
                        metadata=meta,
                    )
                )
    return chunks


def chunks_from_articles_dict(data: dict[str, str]) -> list[LegalChunk]:
    chunks: list[LegalChunk] = []
    for key, text in data.items():
        doc_id, _, article = key.partition("_")
        meta = LegalMetadata(source="articles.json", doc_id=doc_id, article=article or None, hierarchy_path=f"Văn bản > Điều {article}")
        chunks.append(LegalChunk(chunk_id=f"article:{key}", text=normalize_text(text), citation=f"{doc_id}, Điều {article}", metadata=meta))
    return chunks


def prepare_corpus(
    detail_dir: str | None,
    articles_json: str | None,
    out_path: str,
    seed_path: str | None = None,
    strict_seeds: bool = True,
) -> int:
    all_chunks: list[LegalChunk] = []
    source_paths: list[str] = []
    allowed_numbers: set[str] | None = None
    if seed_path:
        allowed_numbers = {
            normalized_doc_number(seed.get("doc_number"))
            for seed in read_json(seed_path)
            if seed.get("doc_number")
        }
    if detail_dir:
        for path in sorted(glob.glob(str(Path(detail_dir) / "*.json"))):
            detail = read_json(path)
            props = detail.get("thuoc_tinh") or {}
            number = normalized_doc_number(props.get("so_hieu") or (detail.get("crawler_seed") or {}).get("doc_number"))
            if allowed_numbers is not None and number not in allowed_numbers:
                continue
            source_paths.append(path)
            all_chunks.extend(chunks_from_detail(detail))
    if articles_json:
        source_paths.append(articles_json)
        all_chunks.extend(chunks_from_articles_dict(read_json(articles_json)))
    seen: set[str] = set()
    deduped: list[LegalChunk] = []
    for chunk in all_chunks:
        if chunk.chunk_id not in seen:
            deduped.append(chunk)
            seen.add(chunk.chunk_id)
    if allowed_numbers is not None and strict_seeds:
        indexed_numbers = {normalized_doc_number(chunk.metadata.doc_number) for chunk in deduped}
        missing = sorted(number for number in allowed_numbers if number not in indexed_numbers)
        if missing:
            raise ValueError(f"Missing valid article chunks for seeded documents: {', '.join(missing)}")
    write_jsonl(out_path, (chunk.to_dict() for chunk in deduped))
    write_corpus_manifest(out_path, len(deduped), source_paths, seed_path)
    return len(deduped)
