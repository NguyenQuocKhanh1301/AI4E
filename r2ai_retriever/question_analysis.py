from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .text import tokenize


TOPIC_RULES = {
    "SME support": ["doanh nghiệp nhỏ", "doanh nghiệp vừa", "sme", "hỗ trợ", "khởi nghiệp sáng tạo", "chuỗi giá trị"],
    "Tax & invoice": ["thuế", "gtgt", "tndn", "tncn", "hóa đơn", "khai thuế", "mã số thuế"],
    "Labor & insurance": ["lao động", "hợp đồng lao động", "bảo hiểm xã hội", "bhxh", "tiền lương", "công đoàn"],
    "Business registration": ["đăng ký doanh nghiệp", "hộ kinh doanh", "thành lập", "vốn điều lệ", "người đại diện"],
    "Accounting & finance": ["kế toán", "báo cáo tài chính", "tín dụng", "bảo lãnh", "quỹ phát triển"],
    "Procurement": ["đấu thầu", "nhà thầu", "hồ sơ mời thầu", "lựa chọn nhà thầu"],
    "IP & commerce": [
        "nhãn hiệu",
        "sở hữu trí tuệ",
        "sở hữu công nghiệp",
        "văn bằng bảo hộ",
        "sáng chế",
        "quyền tác giả",
        "thương mại điện tử",
        "người tiêu dùng",
        "dữ liệu cá nhân",
    ],
    "Import-export": ["hải quan", "nhập khẩu", "xuất khẩu", "xuất xứ", "lô hàng"],
    "Sanctions": ["xử phạt", "phạt", "khắc phục", "vi phạm", "bị xử lý"],
}


def classify_question(question: str) -> list[str]:
    q = question.lower()
    topics = [topic for topic, keywords in TOPIC_RULES.items() if any(keyword in q for keyword in keywords)]
    return topics or ["Other"]


def analyze_questions(rows: list[dict[str, Any]], top_terms: int = 40) -> dict[str, Any]:
    topic_counts: Counter[str] = Counter()
    topic_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    term_counts: Counter[str] = Counter()

    for row in rows:
        question = str(row.get("question") or "")
        for topic in classify_question(question):
            topic_counts[topic] += 1
            if len(topic_samples[topic]) < 5:
                topic_samples[topic].append({"id": row.get("id"), "question": question})
        term_counts.update(tokenize(question))

    return {
        "n_questions": len(rows),
        "topics": [{"topic": topic, "count": count, "samples": topic_samples[topic]} for topic, count in topic_counts.most_common()],
        "top_terms": term_counts.most_common(top_terms),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Question Topic Report", "", f"Total questions: {report['n_questions']}", "", "## Topics", ""]
    for item in report["topics"]:
        lines.append(f"### {item['topic']} - {item['count']}")
        for sample in item["samples"]:
            lines.append(f"- `{sample['id']}` {sample['question']}")
        lines.append("")
    lines.append("## Top Terms")
    lines.append("")
    lines.append(", ".join(f"{term} ({count})" for term, count in report["top_terms"]))
    lines.append("")
    return "\n".join(lines)
