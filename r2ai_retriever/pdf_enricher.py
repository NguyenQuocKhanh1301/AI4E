from __future__ import annotations

import html
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .content_quality import assess_content_html
from .io_utils import read_json, write_json
from .text import normalize_text


HEADERS = {
    "User-Agent": "R2AI-Retriever/0.1 (+local research)",
    "Accept": "application/pdf,application/msword,*/*;q=0.8",
}


def _safe_name(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", value).strip("_")[:120] or "file"


def _download(url: str, out_path: Path, timeout: int = 60) -> int:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    return len(data)


def _extract_pdf_text(path: Path) -> str:
    texts: list[str] = []
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Missing dependency pypdf. Install requirements.txt or use the bundled Codex Python runtime.") from exc

    reader = PdfReader(str(path))
    for page in reader.pages:
        texts.append(page.extract_text() or "")
    text = normalize_text("\n".join(texts))
    if text:
        return text

    try:
        import pdfplumber
    except ImportError:
        return ""

    with pdfplumber.open(path) as pdf:
        return normalize_text("\n".join(page.extract_text() or "" for page in pdf.pages))


def _text_to_content_html(text: str, title: str = "") -> str:
    text = normalize_text(text)
    if not text:
        return ""
    body_match = re.search(r"(?=Điều\s+1[\s.:])", text)
    body = text[body_match.start() :] if body_match else text
    parts = re.split(r"(?=Điều\s+\d+[a-zA-Z]?\s*[.:])", body)
    paras = [f'<p class="prov-content">{html.escape(title)}</p>'] if title else []
    for part in parts:
        part = normalize_text(part)
        if part:
            css = "prov-article" if re.match(r"^Điều\s+\d+[a-zA-Z]?\s*[.:]", part) else "prov-content"
            paras.append(f'<p class="{css}">{html.escape(part)}</p>')
    return "\n".join(paras)


def enrich_detail_pdf(detail_path: Path, files_dir: Path, download: bool = True, timeout: int = 60) -> dict[str, Any]:
    detail = read_json(detail_path)
    doc_id = str(detail.get("doc_id") or detail_path.stem)
    props = detail.get("thuoc_tinh") or {}
    title = props.get("ten_van_ban") or (detail.get("noi_dung") or {}).get("title") or ""
    files = detail.get("files_dinh_kem") or []

    extracted_texts: list[str] = []
    file_reports: list[dict[str, Any]] = []
    for idx, item in enumerate(files):
        url = item.get("url") or ""
        if not url:
            continue
        suffix = Path(urllib.parse.urlparse(url).path).suffix.lower() or ".bin"
        local_path = files_dir / f"{_safe_name(doc_id)}_{idx + 1}{suffix}"
        report = {"url": url, "local_path": str(local_path), "downloaded": False, "extracted_chars": 0}
        if download and not local_path.exists():
            try:
                report["bytes"] = _download(url, local_path, timeout=timeout)
                report["downloaded"] = True
                time.sleep(0.2)
            except Exception as exc:
                report["error"] = str(exc)
                file_reports.append(report)
                continue
        elif local_path.exists():
            report["bytes"] = local_path.stat().st_size

        item["local_path"] = str(local_path)
        if local_path.suffix.lower() == ".pdf" and local_path.exists():
            try:
                text = _extract_pdf_text(local_path)
            except Exception as exc:
                report["error"] = str(exc)
            else:
                report["extracted_chars"] = len(text)
                if text:
                    extracted_texts.append(text)
        file_reports.append(report)

    merged_text = normalize_text("\n".join(extracted_texts))
    content_html = _text_to_content_html(merged_text, title)
    assessment = assess_content_html(content_html, props.get("so_hieu")) if content_html else None
    if assessment and assessment.valid:
        detail.setdefault("noi_dung", {})
        detail["noi_dung"]["content_html"] = content_html
        detail["noi_dung"]["content_length"] = len(content_html)
        detail["noi_dung"]["pdf_text_length"] = len(merged_text)
        detail.setdefault("thuoc_tinh", {})
        detail["thuoc_tinh"]["has_content"] = True
    detail["pdf_enrichment"] = {
        "files": file_reports,
        "merged_text_length": len(merged_text),
        "content_valid": bool(assessment and assessment.valid),
        "quality_reasons": list(assessment.reasons) if assessment else ["empty_extracted_text"],
    }
    write_json(detail_path, detail)
    return detail["pdf_enrichment"]


def enrich_detail_dir(detail_dir: str, files_dir: str, limit: int | None = None, download: bool = True) -> dict[str, Any]:
    detail_paths = sorted(Path(detail_dir).glob("*.json"))
    if limit:
        detail_paths = detail_paths[:limit]
    out_files_dir = Path(files_dir)
    results = []
    for path in detail_paths:
        try:
            report = enrich_detail_pdf(path, out_files_dir, download=download)
            status = "ok" if report.get("content_valid") else "empty"
            results.append({"path": str(path), "status": status, "report": report})
        except Exception as exc:
            results.append({"path": str(path), "status": "error", "message": str(exc)})
    summary = {
        "detail_dir": detail_dir,
        "files_dir": files_dir,
        "total": len(results),
        "ok": sum(1 for r in results if r["status"] == "ok"),
        "empty": sum(1 for r in results if r["status"] == "empty"),
        "error": sum(1 for r in results if r["status"] == "error"),
        "results": results,
    }
    write_json(Path(detail_dir).parent / "pdf_enrichment_report.json", summary)
    return summary
