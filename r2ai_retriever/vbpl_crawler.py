from __future__ import annotations

import json
import html
import re
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .content_quality import assess_content_html, provision_blocks_to_html, provision_elements
from .io_utils import read_json, write_json
from .text import normalize_text


VBPL_BASE = "https://vbpl.vn"
DEFAULT_HEADERS = {
    "User-Agent": "R2AI-Retriever/0.1 (+local research; contact team)",
    "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
}


@dataclass(slots=True)
class CrawlResult:
    seed: dict[str, Any]
    status: str
    detail_path: str | None = None
    message: str = ""


class VbplCrawler:
    def __init__(self, out_dir: str, delay_seconds: float = 0.7, timeout: int = 30) -> None:
        self.out_dir = Path(out_dir)
        self.delay_seconds = delay_seconds
        self.timeout = timeout
        self.raw_dir = self.out_dir / "raw"
        self.detail_dir = self.out_dir / "json"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.detail_dir.mkdir(parents=True, exist_ok=True)

    def _request(self, url: str, accept_json: bool = False) -> tuple[int, str, str]:
        headers = dict(DEFAULT_HEADERS)
        if accept_json:
            headers["Accept"] = "application/json,text/plain,*/*"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = resp.read()
            content_type = resp.headers.get("Content-Type", "")
            charset = resp.headers.get_content_charset() or "utf-8"
            return resp.status, body.decode(charset, errors="replace"), content_type

    def _save_raw(self, name: str, content: str) -> Path:
        safe = re.sub(r"[^0-9A-Za-z_.-]+", "_", name).strip("_")[:120] or "raw"
        path = self.raw_dir / f"{safe}.html"
        path.write_text(content, encoding="utf-8")
        return path

    def search_candidates(self, query: str) -> list[dict[str, Any]]:
        urls = [
            f"{VBPL_BASE}/tim-kiem?keyword={urllib.parse.quote(query)}",
            f"{VBPL_BASE}/van-ban?keyword={urllib.parse.quote(query)}",
            f"{VBPL_BASE}/pages/vbpq-timkiem.aspx?keyword={urllib.parse.quote(query)}",
        ]
        candidates: list[dict[str, Any]] = []
        for url in urls:
            try:
                status, content, _ = self._request(url)
            except Exception:
                continue
            self._save_raw(f"search_{query}_{len(candidates)}", content)
            candidates.extend(self._extract_candidates(content))
            if status == 200 and candidates:
                break
            time.sleep(self.delay_seconds)
        return self._dedupe_candidates(candidates)

    def _extract_candidates(self, html: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        patterns = [
            r'href=["\']([^"\']*(?:van-ban|documents?)[^"\']*(?:\d{4,}|--\d+)[^"\']*)["\']',
            r'"url_chi_tiet"\s*:\s*"([^"]+)"',
            r'"url"\s*:\s*"([^"]*(?:van-ban|chi-tiet)[^"]*)"',
        ]
        for pattern in patterns:
            for match in re.finditer(pattern, html, flags=re.IGNORECASE):
                url = match.group(1).replace("\\/", "/")
                if url.startswith("/"):
                    url = f"{VBPL_BASE}{url}"
                doc_id = self._doc_id_from_url(url)
                if doc_id:
                    out.append({"doc_id": doc_id, "url": url})
        return out

    def _dedupe_candidates(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for row in rows:
            key = row.get("doc_id") or row.get("url")
            if key and key not in seen:
                out.append(row)
                seen.add(key)
        return out

    @staticmethod
    def _doc_id_from_url(url: str) -> str | None:
        matches = re.findall(r"(?:--|/)(\d{4,})(?:[/?#]|$)", url)
        return matches[-1] if matches else None

    def crawl_seed(self, seed: dict[str, Any]) -> CrawlResult:
        queries = [seed.get("doc_number"), seed.get("title"), *(seed.get("keywords") or [])]
        queries = [normalize_text(str(q)) for q in queries if q]
        candidates: list[dict[str, Any]] = []
        for query in queries:
            candidates.extend(self.search_candidates(query))
            if candidates:
                break
            time.sleep(self.delay_seconds)
        if not candidates:
            return CrawlResult(seed=seed, status="not_found", message="No candidate URL found from VBPL search")
        candidate = candidates[0]
        detail = self.fetch_detail(candidate["url"], seed=seed, doc_id=candidate.get("doc_id"))
        if detail:
            path = self.detail_dir / f"{detail['doc_id']}.json"
            write_json(path, detail)
            return CrawlResult(seed=seed, status="ok", detail_path=str(path))
        return CrawlResult(seed=seed, status="failed", message=f"Could not parse candidate {candidate['url']}")

    def fetch_detail(self, url: str, seed: dict[str, Any] | None = None, doc_id: str | None = None) -> dict[str, Any] | None:
        try:
            _, content, content_type = self._request(url)
        except Exception:
            return None
        doc_id = doc_id or self._doc_id_from_url(url)
        if not doc_id:
            return None
        self._save_raw(f"detail_{doc_id}", content)
        title = self._extract_title(content) or (seed or {}).get("title") or ""
        doc_number = (seed or {}).get("doc_number") or self._extract_doc_number(content) or ""
        content_html = self._extract_content_html(content)
        assessment = assess_content_html(content_html, doc_number) if content_html else None
        if not assessment or not assessment.valid:
            return None
        props = {
            "id": doc_id,
            "so_hieu": doc_number,
            "ten_van_ban": title,
            "loai_van_ban": self._infer_doc_type(doc_number, title),
            "co_quan_ban_hanh": "",
            "ngay_ban_hanh": None,
            "hieu_luc_tu": None,
            "hieu_luc_den": None,
            "trang_thai_hieu_luc": "",
            "url_chi_tiet": url,
            "ngon_ngu": "vi",
            "has_content": True,
        }
        return {
            "doc_id": doc_id,
            "thuoc_tinh": props,
            "noi_dung": {
                "id": doc_id,
                "title": title,
                "content_html": content_html,
                "content_length": len(content_html),
            },
            "luoc_do": {"van_ban_duoc_tac_dong": [], "van_ban_tac_dong": []},
            "lich_su": [],
            "files_dinh_kem": [],
            "crawler_seed": seed or {},
            "crawler_content_type": content_type,
            "content_assessment": asdict(assessment),
        }

    def _extract_title(self, content: str) -> str:
        for pattern in [
            r'"title"\s*:\s*"([^"]{10,500})"',
            r'<title>(.*?)</title>',
            r'<h1[^>]*>(.*?)</h1>',
        ]:
            match = re.search(pattern, content, flags=re.IGNORECASE | re.DOTALL)
            if match:
                return normalize_text(re.sub(r"<[^>]+>", " ", match.group(1)))
        return ""

    def _extract_doc_number(self, content: str) -> str:
        match = re.search(r"\b\d{1,4}/\d{4}/(?:QH\d+|NĐ-CP|TT-[A-ZĐ]+|TTLT-[A-ZĐ-]+)\b", content)
        return match.group(0) if match else ""

    def _extract_content_html(self, content: str) -> str:
        blocks = provision_elements(content)
        if blocks:
            return provision_blocks_to_html(blocks)
        next_payload = self._extract_next_payload_text(content)
        if next_payload:
            return self._plain_text_to_article_html(next_payload)
        # Do not turn an arbitrary full webpage into legal content. A missing
        # body is safer than indexing menus, scripts and footer text.
        return ""

    def _extract_next_payload_text(self, content: str) -> str:
        chunks = re.findall(r'self\.__next_f\.push\(\[1,"([\s\S]*?)"\]\)</script>', content)
        if not chunks:
            return ""
        decoded = []
        for chunk in chunks:
            try:
                decoded.append(json.loads(f'"{chunk}"'))
            except Exception:
                decoded.append(chunk)
        text = "\n".join(decoded)
        text = re.sub(r"\\u003c[^>]+\\u003e", " ", text)
        return normalize_text(text)

    def _plain_text_to_article_html(self, text: str) -> str:
        parts = re.split(r"(?im)(?=^\s*Điều\s+\d+[a-zA-Z]?\s*(?:[.:]|$))", text)
        paras = []
        for part in parts:
            part = normalize_text(part)
            if not part:
                continue
            cls = "prov-article" if re.match(r"Điều\s+\d+", part, re.IGNORECASE) else "prov-content"
            paras.append(f'<p class="{cls}">{html.escape(part)}</p>')
        return "\n".join(paras)

    def _infer_doc_type(self, doc_number: str, title: str) -> str:
        s = f"{doc_number} {title}".lower()
        if "qh" in doc_number.lower() or "luật" in s:
            return "Luật"
        if "nđ-cp" in doc_number.lower() or "nghị định" in s:
            return "Nghị định"
        if "tt-" in doc_number.lower() or "thông tư" in s:
            return "Thông tư"
        return ""


def crawl_seeds(seed_path: str, out_dir: str, limit: int | None = None) -> dict[str, Any]:
    seeds = read_json(seed_path)
    if limit:
        seeds = seeds[:limit]
    crawler = VbplCrawler(out_dir=out_dir)
    results = [asdict(crawler.crawl_seed(seed)) for seed in seeds]
    report = {
        "seed_path": seed_path,
        "out_dir": out_dir,
        "total": len(results),
        "ok": sum(1 for r in results if r["status"] == "ok"),
        "results": results,
    }
    write_json(Path(out_dir) / "crawl_report.json", report)
    return report
