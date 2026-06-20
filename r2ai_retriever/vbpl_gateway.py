from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .content_quality import assess_content_html
from .io_utils import read_json, write_json
from .text import normalize_text


BASE_API = "https://vbpl-bientap-gateway.moj.gov.vn/api"
SEARCH_URL = f"{BASE_API}/qtdc/public/doc/all"
DETAIL_URL = f"{BASE_API}/qtdc/public/doc/{{doc_id}}"
HEADERS = {
    "Accept": "application/json",
    "Content-Type": "application/json",
    "User-Agent": "R2AI-Retriever/0.1 (+local corpus enrichment)",
}

REFERENCE_TYPE_MAP = {
    3: "Căn cứ",
    10: "Sửa đổi, bổ sung",
    12: "Thay thế",
}


@dataclass(slots=True)
class EnrichResult:
    doc_number: str
    status: str
    detail_path: str | None = None
    vbpl_id: str | None = None
    message: str = ""


def _api_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 40) -> dict[str, Any]:
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        method = "POST"
    req = urllib.request.Request(url, data=data, method=method, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    return obj.get("data") if isinstance(obj, dict) and "data" in obj else obj


def _norm_doc_number(value: str | None) -> str:
    text = normalize_text(value or "").lower()
    text = text.replace(" ", "").replace("\u00a0", "")
    return text


def _dict_name(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("name") or value.get("title") or "")
    if isinstance(value, list):
        names = [_dict_name(item) for item in value]
        return ", ".join(name for name in names if name)
    return str(value or "")


def _first_list_name(value: Any) -> str:
    if not isinstance(value, list):
        return _dict_name(value)
    names: list[str] = []
    for item in value:
        if isinstance(item, dict):
            names.append(_dict_name(item.get("agency") or item.get("organization") or item))
    return ", ".join(name for name in names if name)


def _detail_url(doc_id: str, title: str | None = None) -> str:
    return f"https://vbpl.vn/van-ban/chi-tiet/{doc_id}"


def _content_from_detail(detail: dict[str, Any]) -> str:
    content = detail.get("documentContent") or {}
    if isinstance(content, dict):
        return str(content.get("content") or "")
    return ""


def _relations_from_vbpl(vbpl: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    impacted: list[dict[str, Any]] = []
    raw_relations: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for reference in vbpl.get("references") or []:
        relation_type = int(reference.get("referenceType") or 0)
        target = reference.get("targetDocument") or {}
        target_id = str(target.get("id") or "")
        target_number = str(target.get("docNum") or "")
        key = (relation_type, target_id or target_number)
        if not key[1] or key in seen:
            continue
        seen.add(key)
        raw = {
            "reference_type": relation_type,
            "target_id": target_id,
            "target_doc_number": target_number,
            "target_title": target.get("title") or "",
        }
        raw_relations.append(raw)
        relation_name = REFERENCE_TYPE_MAP.get(relation_type)
        if relation_name:
            impacted.append(
                {
                    "id": target_id or target_number,
                    "so_hieu": target_number,
                    "ten_van_ban": target.get("title") or "",
                    "quan_he": relation_name,
                }
            )
    return {"van_ban_duoc_tac_dong": impacted, "van_ban_tac_dong": []}, raw_relations


def _local_detail_from_vbpl(vbpl: dict[str, Any], seed: dict[str, Any] | None, existing: dict[str, Any] | None) -> dict[str, Any]:
    existing = dict(existing or {})
    seed = seed or existing.get("crawler_seed") or {}
    props = dict(existing.get("thuoc_tinh") or {})
    content_html = _content_from_detail(vbpl)
    vbpl_id = str(vbpl.get("id") or "")
    doc_number = str(vbpl.get("docNum") or props.get("so_hieu") or seed.get("doc_number") or "")
    title = str(vbpl.get("title") or props.get("ten_van_ban") or seed.get("title") or "")
    props.update(
        {
            "id": props.get("id") or vbpl_id,
            "so_hieu": doc_number,
            "ten_van_ban": title,
            "loai_van_ban": _dict_name(vbpl.get("docType")) or props.get("loai_van_ban") or "",
            "co_quan_ban_hanh": vbpl.get("agencyName") or _first_list_name(vbpl.get("documentIssues")) or props.get("co_quan_ban_hanh") or "",
            "ngay_ban_hanh": vbpl.get("issueDate") or props.get("ngay_ban_hanh"),
            "hieu_luc_tu": vbpl.get("effFrom") or props.get("hieu_luc_tu"),
            "hieu_luc_den": vbpl.get("effTo") or props.get("hieu_luc_den"),
            "trang_thai_hieu_luc": _dict_name(vbpl.get("effStatus")) or props.get("trang_thai_hieu_luc") or "",
            "url_chi_tiet": props.get("url_chi_tiet") or _detail_url(vbpl_id, title),
            "ngay_cap_nhat": vbpl.get("updatedDate") or props.get("ngay_cap_nhat"),
            "ngon_ngu": vbpl.get("lang") or props.get("ngon_ngu") or "vi",
            "has_content": bool(content_html) or props.get("has_content") or False,
        }
    )
    extra = dict(existing.get("extra") or {})
    relations, raw_relations = _relations_from_vbpl(vbpl)
    extra["vbpl_gateway"] = {
        "id": vbpl_id,
        "url": _detail_url(vbpl_id, title),
        "has_original_pdf": vbpl.get("hasOriginalPdf"),
        "has_ai_processed": vbpl.get("hasAIProcessed"),
        "has_clause_relation": vbpl.get("hasClauseRelation"),
        "raw_relations": raw_relations,
    }
    existing.update(
        {
            "doc_id": existing.get("doc_id") or f"vbpl-{vbpl_id}",
            "thuoc_tinh": props,
            "noi_dung": {
                "id": vbpl_id,
                "title": title,
                "content_html": content_html,
                "content_length": len(content_html),
            },
            "luoc_do": relations,
            "lich_su": existing.get("lich_su") or [],
            "files_dinh_kem": existing.get("files_dinh_kem") or [],
            "crawler_seed": seed,
            "extra": extra,
            "crawled_at": datetime.now(timezone.utc).isoformat(),
            "content_assessment": asdict(assess_content_html(content_html, doc_number)),
        }
    )
    return existing


class VbplGatewayClient:
    def __init__(self, delay_seconds: float = 0.35) -> None:
        self.delay_seconds = delay_seconds

    def search_by_doc_number(self, doc_number: str, page_size: int = 100) -> list[dict[str, Any]]:
        payload = {
            "pageNumber": 1,
            "pageSize": page_size,
            "keyword": doc_number,
            "score": True,
        }
        data = _api_json(SEARCH_URL, payload=payload)
        return list(data.get("items") or []) if isinstance(data, dict) else []

    def choose_candidate(self, doc_number: str, candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        rows = self.choose_candidates(doc_number, candidates)
        return rows[0] if rows else None

    def choose_candidates(self, doc_number: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        target = _norm_doc_number(doc_number)
        exact = [row for row in candidates if _norm_doc_number(row.get("docNum")) == target]
        if not exact:
            return []
        vietnamese = [row for row in exact if not str(row.get("id") or "").startswith("vbpqta_")]
        pool = vietnamese or exact
        pool.sort(key=lambda row: (str(row.get("id") or "").startswith("vbpqta_"), str(row.get("issueDate") or "")), reverse=False)
        return pool

    def fetch_detail(self, doc_id: str) -> dict[str, Any]:
        return _api_json(DETAIL_URL.format(doc_id=doc_id))

    def enrich_one(self, seed: dict[str, Any], existing_path: Path | None, out_path: Path) -> EnrichResult:
        doc_number = str(seed.get("doc_number") or "")
        if not doc_number:
            return EnrichResult(doc_number="", status="skipped", message="Missing doc_number")
        candidates = self.search_by_doc_number(doc_number)
        exact_candidates = self.choose_candidates(doc_number, candidates)
        if not exact_candidates:
            return EnrichResult(doc_number=doc_number, status="not_found", message=f"No exact VBPL match among {len(candidates)} candidates")
        failures: list[str] = []
        for candidate in exact_candidates:
            vbpl_id = str(candidate.get("id") or "")
            detail = self.fetch_detail(vbpl_id)
            content_html = _content_from_detail(detail)
            assessment = assess_content_html(content_html, doc_number)
            if not assessment.valid:
                failures.append(f"{vbpl_id}: {', '.join(assessment.reasons)}")
                continue
            existing = read_json(existing_path) if existing_path and existing_path.exists() else None
            merged = _local_detail_from_vbpl(detail, seed, existing)
            write_json(out_path, merged)
            return EnrichResult(doc_number=doc_number, status="ok", detail_path=str(out_path), vbpl_id=vbpl_id)
        return EnrichResult(
            doc_number=doc_number,
            status="invalid_content",
            vbpl_id=str(exact_candidates[0].get("id") or ""),
            message="; ".join(failures),
        )


def _seed_by_number(seed_path: str | Path) -> dict[str, dict[str, Any]]:
    seeds = read_json(seed_path)
    return {_norm_doc_number(seed.get("doc_number")): seed for seed in seeds}


def _existing_by_number(detail_dir: str | Path) -> dict[str, Path]:
    rows: dict[str, Path] = {}
    for path in sorted(Path(detail_dir).glob("*.json")):
        try:
            detail = read_json(path)
        except Exception:
            continue
        props = detail.get("thuoc_tinh") or {}
        number = props.get("so_hieu") or (detail.get("crawler_seed") or {}).get("doc_number")
        if number:
            rows[_norm_doc_number(number)] = path
    return rows


def _needs_content(path: Path) -> bool:
    try:
        detail = read_json(path)
    except Exception:
        return True
    content = (detail.get("noi_dung") or {}).get("content_html") or ""
    props = detail.get("thuoc_tinh") or {}
    expected_number = props.get("so_hieu") or (detail.get("crawler_seed") or {}).get("doc_number")
    return not assess_content_html(str(content), expected_number).valid


def enrich_detail_dir(seed_path: str, detail_dir: str, out_dir: str | None = None, limit: int | None = None, missing_only: bool = True) -> dict[str, Any]:
    seeds = list(read_json(seed_path))
    if limit:
        seeds = seeds[:limit]
    by_number = _existing_by_number(detail_dir)
    out_base = Path(out_dir) if out_dir else Path(detail_dir)
    out_base.mkdir(parents=True, exist_ok=True)
    client = VbplGatewayClient()
    results: list[dict[str, Any]] = []
    for seed in seeds:
        number_key = _norm_doc_number(seed.get("doc_number"))
        existing_path = by_number.get(number_key)
        if missing_only and existing_path and not _needs_content(existing_path):
            results.append(asdict(EnrichResult(doc_number=seed.get("doc_number") or "", status="skipped_has_content", detail_path=str(existing_path))))
            continue
        out_path = out_base / (existing_path.name if existing_path else re.sub(r"[^0-9A-Za-z_.-]+", "_", seed.get("doc_number") or "vbpl").strip("_") + ".json")
        try:
            result = client.enrich_one(seed, existing_path, out_path)
        except Exception as exc:
            result = EnrichResult(doc_number=seed.get("doc_number") or "", status="error", message=str(exc))
        results.append(asdict(result))
        time.sleep(client.delay_seconds)
    report = {
        "seed_path": seed_path,
        "detail_dir": detail_dir,
        "out_dir": str(out_base),
        "total": len(results),
        "ok": sum(1 for row in results if row["status"] == "ok"),
        "skipped_has_content": sum(1 for row in results if row["status"] == "skipped_has_content"),
        "not_found": sum(1 for row in results if row["status"] == "not_found"),
        "invalid_content": sum(1 for row in results if row["status"] == "invalid_content"),
        "error": sum(1 for row in results if row["status"] == "error"),
        "results": results,
    }
    write_json(out_base.parent / "vbpl_gateway_enrich_report.json", report)
    return report
