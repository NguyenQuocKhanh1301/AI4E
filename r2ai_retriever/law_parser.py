from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

from .content_quality import ARTICLE_HEADING_RE, provision_elements, visible_text
from .text import normalize_text


ARTICLE_RE = ARTICLE_HEADING_RE
CLAUSE_RE = re.compile(r"^(\d+[a-zA-Z]?)\.\s*(.*)$")
POINT_RE = re.compile(r"^([a-zA-ZđĐ])\)\s*(.*)$")
CHAPTER_RE = re.compile(r"^Chương\s+([IVXLCDM]+|\d+)\b\s*(.*)", re.IGNORECASE)
SECTION_RE = re.compile(r"^Mục\s+(\d+)\b\s*(.*)", re.IGNORECASE)


@dataclass(slots=True)
class LawBlock:
    kind: str
    text: str


@dataclass(slots=True)
class ArticleNode:
    article: str
    title: str = ""
    chapter: str | None = None
    section: str | None = None
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return normalize_text("\n".join(self.lines))


class _ProvHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._capture = False
        self._class = ""
        self._buf: list[str] = []
        self.blocks: list[LawBlock] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "p":
            return
        classes = dict(attrs).get("class") or ""
        prov = next((c for c in classes.split() if c.startswith("prov-")), "")
        self._capture = bool(prov)
        self._class = prov.replace("prov-", "") if prov else ""
        self._buf = []

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buf.append(data)

    def handle_entityref(self, name: str) -> None:
        if self._capture:
            self._buf.append(html.unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:
        if self._capture:
            self._buf.append(html.unescape(f"&#{name};"))

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() != "p" or not self._capture:
            return
        text = normalize_text("".join(self._buf))
        if text:
            self.blocks.append(LawBlock(self._class or "content", text))
        self._capture = False
        self._class = ""
        self._buf = []


def html_to_blocks(content_html: str) -> list[LawBlock]:
    structured = provision_elements(content_html or "")
    if structured:
        return [LawBlock(kind, text) for kind, text in structured]
    parser = _ProvHtmlParser()
    parser.feed(content_html or "")
    if parser.blocks:
        return parser.blocks
    text = visible_text(content_html or "")
    return [LawBlock("content", line.strip()) for line in normalize_text(text).split("\n") if line.strip()]


def parse_articles(content_html: str) -> list[ArticleNode]:
    blocks = html_to_blocks(content_html)
    articles: list[ArticleNode] = []
    current: ArticleNode | None = None
    chapter: str | None = None
    section: str | None = None

    for block in blocks:
        text = block.text
        if CHAPTER_RE.match(text):
            chapter = normalize_text(text)
            section = None
            continue
        if SECTION_RE.match(text):
            section = normalize_text(text)
            continue
        article_match = ARTICLE_RE.match(text)
        if block.kind == "article" or article_match:
            if current:
                articles.append(current)
            article_no = article_match.group(1) if article_match else ""
            title = article_match.group(2).strip() if article_match else ""
            current = ArticleNode(article=article_no, title=title, chapter=chapter, section=section, lines=[text])
            continue
        if current:
            current.lines.append(text)

    if current:
        articles.append(current)
    return articles


def split_article_to_units(article: ArticleNode) -> list[dict[str, str | None]]:
    units: list[dict[str, str | None]] = []
    current_clause: str | None = None
    current_point: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        units.append(
            {
                "article": article.article,
                "clause": current_clause,
                "point": current_point,
                "text": normalize_text("\n".join(buffer)),
            }
        )
        buffer = []

    lines: list[str] = []
    for block_text in article.lines:
        lines.extend(normalize_text(line) for line in block_text.splitlines() if normalize_text(line))
    if lines and ARTICLE_RE.match(lines[0]):
        lines = lines[1:]

    for line in lines:
        clause = CLAUSE_RE.match(line)
        point = POINT_RE.match(line)
        if clause:
            flush()
            current_clause = clause.group(1)
            current_point = None
            buffer.append(line)
        elif point:
            flush()
            current_point = point.group(1).lower()
            buffer.append(line)
        else:
            buffer.append(line)
    flush()
    if units:
        return units
    return [{"article": article.article, "clause": None, "point": None, "text": article.text}]
