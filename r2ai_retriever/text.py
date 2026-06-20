from __future__ import annotations

import re
import unicodedata


LEGAL_TOKEN_RE = re.compile(
    r"\d+/\d{4}/[a-zđ0-9-]+|[a-zà-ỹđ]+|\d+[a-z]?",
    re.IGNORECASE,
)

STOPWORDS = {
    "và",
    "của",
    "cho",
    "các",
    "những",
    "một",
    "khi",
    "thì",
    "là",
    "được",
    "phải",
    "cần",
    "nào",
    "gì",
    "về",
    "theo",
    "trong",
}

QUERY_EXPANSIONS = {
    "sme": ["doanh nghiệp nhỏ và vừa", "dnnvv", "doanh nghiệp siêu nhỏ"],
    "doanh nghiệp nhỏ và vừa": ["sme", "dnnvv", "doanh nghiệp siêu nhỏ", "doanh nghiệp nhỏ", "doanh nghiệp vừa"],
    "thuế": ["quản lý thuế", "gtgt", "tndn", "tncn", "hóa đơn"],
    "bảo hiểm": ["bhxh", "bảo hiểm xã hội", "bảo hiểm y tế", "bảo hiểm thất nghiệp"],
    "đấu thầu": ["nhà thầu", "hồ sơ mời thầu", "ưu đãi trong lựa chọn nhà thầu"],
    "lao động": ["người lao động", "hợp đồng lao động", "tiền lương"],
    "hộ kinh doanh": ["đăng ký hộ kinh doanh", "chuyển đổi thành doanh nghiệp"],
}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    text = normalize_text(text).lower()
    tokens = LEGAL_TOKEN_RE.findall(text)
    if keep_stopwords:
        return tokens
    return [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


def expand_query(query: str) -> str:
    lower = normalize_text(query).lower()
    additions: list[str] = []
    for key, values in QUERY_EXPANSIONS.items():
        if key in lower:
            additions.extend(values)
    if not additions:
        return query
    return f"{query} {' '.join(dict.fromkeys(additions))}"


def compact_snippet(text: str, max_chars: int = 700) -> str:
    text = normalize_text(text)
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0]
    return f"{cut}..."
