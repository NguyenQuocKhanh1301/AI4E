from __future__ import annotations

import html
import re
from dataclasses import dataclass
from html.parser import HTMLParser

from .text import normalize_text


ARTICLE_HEADING_RE = re.compile(
    r"^\s*Điều\s+(\d+[a-zA-Z]?)(?=\s|[.:]|$)(?:\s*[.:]\s*|\s+)?(.*)$",
    re.IGNORECASE,
)
CHAPTER_HEADING_RE = re.compile(r"^\s*Chương\s+(?:[IVXLCDM]+|\d+)\b", re.IGNORECASE)
SECTION_HEADING_RE = re.compile(r"^\s*Mục\s+\d+\b", re.IGNORECASE)
JUNK_PATTERNS = {
    "script": re.compile(r"<script\b|\$\(document\)|document\.createElement", re.IGNORECASE),
    "style": re.compile(r"\.similar-document-control\s*\{|\.col1\s*\{", re.IGNORECASE),
    "page_chrome": re.compile(
        r"block_detail|similar-document-control|preview-file|"
        r"©\s*Cổng Thông tin điện tử Chính phủ|Tất cả văn bản\s+Văn bản mới",
        re.IGNORECASE,
    ),
}


class _VisibleTextParser(HTMLParser):
    _BLOCK_TAGS = {"p", "div", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6"}
    _IGNORED_TAGS = {"script", "style", "noscript", "template", "svg"}
    _VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self, target_id: str | None = None) -> None:
        super().__init__(convert_charrefs=True)
        self.target_id = target_id
        self.depth = 0
        self.target_depth: int | None = None
        self.ignore_depth = 0
        self.parts: list[str] = []
        self.found_target = False

    @property
    def active(self) -> bool:
        return self.target_id is None or self.target_depth is not None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        next_depth = self.depth + 1
        attr_map = dict(attrs)
        if self.target_id and self.target_depth is None and attr_map.get("id") == self.target_id:
            self.target_depth = next_depth
            self.found_target = True
        if self.active and tag in self._IGNORED_TAGS:
            self.ignore_depth += 1
        if self.active and self.ignore_depth == 0 and tag == "br":
            self.parts.append("\n")
        if tag not in self._VOID_TAGS:
            self.depth = next_depth

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.active and self.ignore_depth == 0 and tag.lower() in {"br", "hr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.active and self.ignore_depth == 0:
            self.parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.active and self.ignore_depth == 0 and tag in self._BLOCK_TAGS:
            self.parts.append("\n")
        if self.active and tag in self._IGNORED_TAGS and self.ignore_depth:
            self.ignore_depth -= 1
        if self.target_depth is not None and self.depth == self.target_depth:
            self.target_depth = None
        if tag not in self._VOID_TAGS:
            self.depth = max(0, self.depth - 1)

    def lines(self) -> list[str]:
        text = html.unescape("".join(self.parts))
        return [normalize_text(line) for line in text.splitlines() if normalize_text(line)]


class _ProvisionElementParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.capture_tag: str | None = None
        self.capture_depth = 0
        self.kind = ""
        self.buffer: list[str] = []
        self.blocks: list[tuple[str, str]] = []
        self.ignore_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _VisibleTextParser._IGNORED_TAGS:
            self.ignore_depth += 1
            return
        if self.ignore_depth:
            return
        if self.capture_tag is not None:
            if tag == "br":
                self.buffer.append("\n")
            if tag not in _VisibleTextParser._VOID_TAGS:
                self.capture_depth += 1
            return
        classes = (dict(attrs).get("class") or "").split()
        provision_class = next((value for value in classes if value.startswith("prov-")), "")
        if provision_class and tag in {"p", "div", "li"}:
            self.capture_tag = tag
            self.capture_depth = 1
            self.kind = provision_class.removeprefix("prov-") or "content"
            self.buffer = []

    def handle_data(self, data: str) -> None:
        if self.capture_tag is not None and not self.ignore_depth:
            self.buffer.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _VisibleTextParser._IGNORED_TAGS and self.ignore_depth:
            self.ignore_depth -= 1
            return
        if self.capture_tag is None or self.ignore_depth:
            return
        self.capture_depth -= 1
        if self.capture_depth == 0:
            text = normalize_text("".join(self.buffer))
            if text:
                self.blocks.append((self.kind, text))
            self.capture_tag = None
            self.kind = ""
            self.buffer = []


def visible_text(content_html: str) -> str:
    parser = _VisibleTextParser()
    parser.feed(content_html or "")
    return normalize_text("\n".join(parser.lines()))


def element_text_lines(content_html: str, element_id: str) -> list[str]:
    start = re.search(
        rf"<(?P<tag>[a-zA-Z0-9]+)\b[^>]*\bid\s*=\s*(['\"]){re.escape(element_id)}\2[^>]*>",
        content_html or "",
        flags=re.IGNORECASE,
    )
    if start:
        # vanban.chinhphu.vn embeds a complete legacy HTML document inside
        # #block_detail. Its markup contains optional/unclosed tags, so depth
        # counting alone can run past the closing div. The nested </html> is a
        # reliable boundary for that document.
        nested_start = re.search(r"<html\b", content_html[start.end() :], flags=re.IGNORECASE)
        if nested_start:
            absolute_start = start.end() + nested_start.start()
            nested_end = re.search(r"</html\s*>", content_html[absolute_start:], flags=re.IGNORECASE)
            if nested_end:
                absolute_end = absolute_start + nested_end.end()
                parser = _VisibleTextParser()
                parser.feed(content_html[absolute_start:absolute_end])
                return parser.lines()
    parser = _VisibleTextParser(target_id=element_id)
    parser.feed(content_html or "")
    return parser.lines() if parser.found_target else []


def provision_elements(content_html: str) -> list[tuple[str, str]]:
    parser = _ProvisionElementParser()
    parser.feed(content_html or "")
    return parser.blocks


def lines_to_provision_html(lines: list[str]) -> str:
    if not any(ARTICLE_HEADING_RE.match(line) for line in lines):
        return ""
    paragraphs: list[str] = []
    for line in lines:
        if ARTICLE_HEADING_RE.match(line):
            kind = "article"
        elif CHAPTER_HEADING_RE.match(line):
            kind = "chapter"
        elif SECTION_HEADING_RE.match(line):
            kind = "section"
        else:
            kind = "content"
        paragraphs.append(f'<p class="prov-{kind}">{html.escape(line)}</p>')
    return "\n".join(paragraphs)


def provision_blocks_to_html(blocks: list[tuple[str, str]]) -> str:
    return "\n".join(
        f'<p class="prov-{re.sub(r"[^a-z0-9_-]+", "-", kind.lower()) or "content"}">{html.escape(text)}</p>'
        for kind, text in blocks
        if normalize_text(text)
    )


def normalized_doc_number(value: str | None) -> str:
    return re.sub(r"\s+", "", normalize_text(value or "").lower())


@dataclass(frozen=True, slots=True)
class ContentAssessment:
    valid: bool
    text_length: int
    article_count: int
    junk_markers: tuple[str, ...]
    reasons: tuple[str, ...]


def assess_content_html(content_html: str, expected_doc_number: str | None = None) -> ContentAssessment:
    raw = content_html or ""
    text = visible_text(raw)
    article_count = sum(1 for line in text.splitlines() if ARTICLE_HEADING_RE.match(line))
    junk_markers = tuple(name for name, pattern in JUNK_PATTERNS.items() if pattern.search(raw) or pattern.search(text))
    reasons: list[str] = []
    if len(text) < 80:
        reasons.append("text_too_short")
    if article_count == 0:
        reasons.append("no_article_headings")
    if junk_markers:
        reasons.append("page_chrome_or_code_detected")
    return ContentAssessment(
        valid=not reasons,
        text_length=len(text),
        article_count=article_count,
        junk_markers=junk_markers,
        reasons=tuple(reasons),
    )
