from __future__ import annotations

import html
import re
import time
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .content_quality import (
    assess_content_html,
    element_text_lines,
    lines_to_provision_html,
    normalized_doc_number,
)
from .io_utils import read_json, write_json
from .text import normalize_text


BASE = "https://vanban.chinhphu.vn"
HEADERS = {
    "User-Agent": "R2AI-Retriever/0.1 (+local research)",
    "Accept": "text/html,*/*;q=0.8",
}


@dataclass(slots=True)
class ChinhPhuResult:
    seed: dict[str, Any]
    status: str
    detail_path: str | None = None
    message: str = ""


class ChinhPhuCrawler:
    def __init__(self, out_dir: str, delay_seconds: float = 0.7, timeout: int = 30) -> None:
        self.out_dir = Path(out_dir)
        self.raw_dir = self.out_dir / "raw"
        self.detail_dir = self.out_dir / "json"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.detail_dir.mkdir(parents=True, exist_ok=True)
        self.delay_seconds = delay_seconds
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))

    def _request(self, url: str, form: dict[str, str] | None = None, referer: str | None = None) -> str:
        headers = dict(HEADERS)
        if referer:
            headers["Referer"] = referer
        data = None
        if form is not None:
            data = urllib.parse.urlencode(form).encode("utf-8")
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        req = urllib.request.Request(url, data=data, headers=headers)
        with self.opener.open(req, timeout=self.timeout) as resp:
            charset = resp.headers.get_content_charset() or "utf-8"
            return resp.read().decode(charset, errors="replace")

    def _save_raw(self, name: str, content: str) -> None:
        safe = re.sub(r"[^0-9A-Za-z_.-]+", "_", name).strip("_")[:120] or "raw"
        (self.raw_dir / f"{safe}.html").write_text(content, encoding="utf-8")

    def search(self, query: str) -> list[dict[str, Any]]:
        landing_url = f"{BASE}/he-thong-van-ban?classid=1&mode=1&maxresults=50"
        landing = self._request(landing_url)
        form = self._extract_form_values(landing)
        form.update(
            {
                "ctrl_191017_163$txtSearchKeyword": query,
                "ctrl_191017_163$drdRecordPerPage": "500",
                "ctrl_191017_163$hidIsSearch": "1",
                "ctrl_191017_163$btnSearch": "Tìm kiếm",
            }
        )
        content = self._request(landing_url, form=form, referer=landing_url)
        self._save_raw(f"search_{query}", content)
        return self._parse_search_results(content)

    def _extract_form_values(self, content: str) -> dict[str, str]:
        values: dict[str, str] = {}
        for tag in re.findall(r"<input\b[^>]*>", content, flags=re.IGNORECASE):
            name = self._attr(tag, "name")
            if not name:
                continue
            input_type = (self._attr(tag, "type") or "text").lower()
            if input_type in {"submit", "button", "image", "file", "reset"}:
                continue
            values[name] = self._attr(tag, "value") or ""

        select_pattern = re.compile(
            r"<select\b(?P<tag>[^>]*)>(?P<body>.*?)</select>",
            flags=re.IGNORECASE | re.DOTALL,
        )
        for match in select_pattern.finditer(content):
            name = self._attr(match.group("tag"), "name")
            if not name:
                continue
            selected = ""
            first = ""
            for option_tag in re.findall(r"<option\b([^>]*)>", match.group("body"), flags=re.IGNORECASE):
                value = self._attr(option_tag, "value") or ""
                if not first:
                    first = value
                if "selected" in option_tag.lower():
                    selected = value
                    break
            values[name] = selected or first
        return values

    def _attr(self, tag: str, name: str) -> str | None:
        match = re.search(rf"{re.escape(name)}\s*=\s*(['\"])(.*?)\1", tag, flags=re.IGNORECASE | re.DOTALL)
        return html.unescape(match.group(2)) if match else None

    def _parse_search_results(self, content: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        row_pattern = re.compile(
            r"<tr[^>]*>\s*"
            r"<td[^>]*>(?P<code_cell>(?:(?!</td>).)*?<span[^>]*class=['\"][^'\"]*code[^'\"]*['\"][^>]*>.*?</span>.*?)</td>\s*"
            r"<td[^>]*>(?P<date_cell>.*?)</td>\s*"
            r"<td[^>]*>(?P<title_cell>.*?)</td>\s*"
            r"</tr>",
            re.DOTALL | re.IGNORECASE,
        )
        for match in row_pattern.finditer(content):
            code_cell = match.group("code_cell")
            date_cell = match.group("date_cell")
            title_cell = match.group("title_cell")
            href = self._first_href(code_cell) or self._first_href(title_cell)
            docid = self._docid_from_href(href or "")
            if not docid:
                continue
            code = self._text_from_class(code_cell, "code")
            issued = self._text_from_class(date_cell, "issued-date") or self._text_from_class(code_cell, "issue-v2")
            title = self._text_from_class(title_cell, "substract")
            file_url = self._first_file_href(title_cell)
            rows.append(
                {
                    "doc_id": docid,
                    "url": urllib.parse.urljoin(BASE, href),
                    "doc_number": code,
                    "issued_date": issued,
                    "title": title,
                    "file_url": file_url,
                }
            )
        return rows

    def _first_href(self, text: str) -> str | None:
        match = re.search(r"href=['\"]([^'\"]+)['\"]", text, flags=re.IGNORECASE)
        return html.unescape(match.group(1)) if match else None

    def _first_file_href(self, text: str) -> str | None:
        for match in re.finditer(r"href=['\"]([^'\"]+)['\"]", text, flags=re.IGNORECASE):
            href = html.unescape(match.group(1))
            if any(href.lower().endswith(ext) for ext in [".pdf", ".doc", ".docx"]):
                return urllib.parse.urljoin(BASE, href)
        return None

    def _docid_from_href(self, href: str) -> str | None:
        parsed = urllib.parse.urlparse(href)
        params = urllib.parse.parse_qs(parsed.query)
        values = params.get("docid")
        return values[0] if values else None

    def _text_from_class(self, source: str, class_name: str) -> str:
        match = re.search(rf'<span[^>]*class=["\'][^"\']*{re.escape(class_name)}[^"\']*["\'][^>]*>(.*?)</span>', source, flags=re.DOTALL | re.IGNORECASE)
        if not match:
            return ""
        return normalize_text(re.sub(r"<[^>]+>", " ", html.unescape(match.group(1))))

    def crawl_seed(self, seed: dict[str, Any]) -> ChinhPhuResult:
        queries = [seed.get("doc_number"), seed.get("title"), *(seed.get("keywords") or [])]
        queries = [normalize_text(str(q)) for q in queries if q]
        for query in queries:
            try:
                candidates = self.search(query)
            except Exception as exc:
                candidates = []
                last_error = str(exc)
            else:
                last_error = ""
            candidate = self._best_candidate(seed, candidates)
            if candidate:
                try:
                    detail = self.fetch_detail(candidate["url"], seed, candidate)
                except Exception as exc:
                    last_error = str(exc)
                    time.sleep(self.delay_seconds)
                    continue
                else:
                    path = self.detail_dir / f"{detail['doc_id']}.json"
                    write_json(path, detail)
                    return ChinhPhuResult(seed=seed, status="ok", detail_path=str(path))
            time.sleep(self.delay_seconds)
        return ChinhPhuResult(seed=seed, status="not_found", message=last_error or "No matching candidate")

    def _best_candidate(self, seed: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not candidates:
            return None
        seed_number = normalized_doc_number(str(seed.get("doc_number") or ""))
        if seed_number:
            for row in candidates:
                if normalized_doc_number(row.get("doc_number") or "") == seed_number:
                    return row
            # A title-only fallback can silently attach a different legal document
            # to a seed. If a document number is known, require an exact match.
            return None
        title_tokens = set(normalize_text(seed.get("title") or "").lower().split())
        scored = []
        for row in candidates:
            row_text = f"{row.get('doc_number', '')} {row.get('title', '')}".lower()
            score = sum(1 for token in title_tokens if token in row_text)
            scored.append((score, row))
        scored.sort(key=lambda x: x[0], reverse=True)
        minimum_overlap = max(2, len(title_tokens) // 3)
        return scored[0][1] if scored and scored[0][0] >= minimum_overlap else None

    def fetch_detail(self, url: str, seed: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
        content = self._request(url)
        doc_id = candidate["doc_id"]
        self._save_raw(f"detail_{doc_id}", content)
        attrs = self._parse_detail_attrs(content)
        file_urls = self._parse_detail_files(content)
        title = attrs.get("Trích yếu") or candidate.get("title") or seed.get("title") or ""
        doc_number = attrs.get("Số ký hiệu") or candidate.get("doc_number") or seed.get("doc_number") or ""
        issued = attrs.get("Ngày ban hành") or candidate.get("issued_date")
        content_html = self._extract_inline_content(content, title)
        assessment = assess_content_html(content_html, doc_number) if content_html else None
        props = {
            "id": doc_id,
            "so_hieu": doc_number,
            "ten_van_ban": title,
            "loai_van_ban": attrs.get("Loại văn bản") or self._infer_doc_type(doc_number, title),
            "co_quan_ban_hanh": attrs.get("Cơ quan ban hành") or "",
            "ngay_ban_hanh": self._to_iso_date(issued),
            "hieu_luc_tu": None,
            "hieu_luc_den": None,
            "trang_thai_hieu_luc": "",
            "url_chi_tiet": url,
            "ngon_ngu": "vi",
            "has_content": bool(assessment and assessment.valid),
        }
        return {
            "doc_id": f"chinhphu-{doc_id}",
            "thuoc_tinh": props,
            "noi_dung": {
                "id": f"chinhphu-{doc_id}",
                "title": title,
                "content_html": content_html,
                "content_length": len(content_html),
            },
            "luoc_do": {"van_ban_duoc_tac_dong": [], "van_ban_tac_dong": []},
            "lich_su": [],
            "files_dinh_kem": [{"url": file_url, "loai_file": Path(urllib.parse.urlparse(file_url).path).suffix.upper().strip(".")} for file_url in file_urls],
            "crawler_seed": seed,
            "crawler_candidate": candidate,
            "crawled_at": datetime.now(timezone.utc).isoformat(),
            "content_assessment": asdict(assessment) if assessment else None,
        }

    def _parse_detail_attrs(self, content: str) -> dict[str, str]:
        text = re.sub(r"<br\s*/?>", "\n", content, flags=re.IGNORECASE)
        text = normalize_text(re.sub(r"<[^>]+>", "\n", html.unescape(text)))
        labels = ["Số ký hiệu", "Ngày ban hành", "Loại văn bản", "Cơ quan ban hành", "Người ký", "Trích yếu"]
        attrs: dict[str, str] = {}
        for idx, label in enumerate(labels):
            next_labels = labels[idx + 1 :]
            end_pattern = "|".join(re.escape(x) for x in next_labels) if next_labels else r"Tài liệu đính kèm|Các văn bản khác|$"
            match = re.search(rf"{re.escape(label)}\s+(.*?)(?=\s+(?:{end_pattern})\s+|$)", text, flags=re.DOTALL)
            if match:
                attrs[label] = normalize_text(match.group(1))
        return attrs

    def _parse_detail_files(self, content: str) -> list[str]:
        urls = []
        for href in re.findall(r"href=['\"]([^'\"]+)['\"]", content, flags=re.IGNORECASE):
            href = html.unescape(href)
            if any(href.lower().endswith(ext) for ext in [".pdf", ".doc", ".docx"]):
                urls.append(urllib.parse.urljoin(BASE, href))
        return list(dict.fromkeys(urls))

    def _extract_inline_content(self, content: str, title: str) -> str:
        # The page contains metadata, scripts, styles, related documents and the
        # footer after this element. Capturing the whole page makes the last
        # article absorb all of that page chrome.
        lines = element_text_lines(content, "block_detail")
        return lines_to_provision_html(lines)

    def _to_iso_date(self, value: str | None) -> str | None:
        if not value:
            return None
        match = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", value)
        if not match:
            return value
        day, month, year = match.groups()
        return f"{year}-{int(month):02d}-{int(day):02d}"

    def _infer_doc_type(self, doc_number: str, title: str) -> str:
        text = f"{doc_number} {title}".lower()
        if "nđ" in text or "nghị định" in text:
            return "Nghị định"
        if "qh" in text or "luật" in text:
            return "Luật"
        if "tt-" in text or "thông tư" in text:
            return "Thông tư"
        return ""


def crawl_seeds(seed_path: str, out_dir: str, limit: int | None = None) -> dict[str, Any]:
    seeds = read_json(seed_path)
    if limit:
        seeds = seeds[:limit]
    crawler = ChinhPhuCrawler(out_dir=out_dir)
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
