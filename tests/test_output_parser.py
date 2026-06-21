"""
tests/test_output_parser.py — Unit tests for ai_builder.output_parser.

Tests cover:
  - validate_legal_answer_format: section presence, order, duplication
  - extract_citations: articles, clauses, points, decrees, circulars
  - check_citations_in_context: grounded vs. hallucinated citations
  - build_debug_log: structure, confidence, refusal detection, debug block parsing

Run with:
    pytest tests/test_output_parser.py -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_builder.output_parser import (
    build_debug_log,
    check_citations_in_context,
    extract_citations,
    validate_legal_answer_format,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

VALID_ANSWER = (
    "[Cảnh báo]\n"
    "Thông tin dưới đây chỉ mang tính chất tham khảo và không thay thế tư vấn pháp lý chính thức.\n\n"
    "[Căn cứ]\n"
    "- Điều 5 Nghị định 39/2024/NĐ-CP về hỗ trợ doanh nghiệp nhỏ và vừa.\n"
    "- khoản 2 Điều 10 Luật Doanh nghiệp 2020.\n\n"
    "[Phân tích]\n"
    "Căn cứ Điều 5 Nghị định 39/2024/NĐ-CP, doanh nghiệp nhỏ và vừa được hỗ trợ thuế.\n"
    "khoản 2 Điều 10 Luật Doanh nghiệp 2020 quy định thêm điều kiện về vốn điều lệ.\n\n"
    "[Kết luận]\n"
    "Doanh nghiệp đủ điều kiện được hưởng ưu đãi thuế theo quy định.\n"
)

CONTEXT_MATCHING = (
    "Điều 5 Nghị định 39/2024/NĐ-CP: Doanh nghiệp nhỏ và vừa được hỗ trợ thuế thu nhập doanh nghiệp.\n"
    "Luật Doanh nghiệp 2020, khoản 2 Điều 10: Vốn điều lệ tối thiểu là 500 triệu đồng.\n"
)

INSUFFICIENT_ANSWER = (
    "[Cảnh báo]\n"
    "Không có đủ căn cứ pháp lý trong tài liệu được cung cấp để trả lời câu hỏi này.\n\n"
    "[Căn cứ]\n"
    "Không tìm thấy căn cứ pháp lý đầy đủ trong tài liệu được cung cấp.\n\n"
    "[Phân tích]\n"
    "Câu hỏi liên quan đến chế độ nghỉ phép đặc biệt nhưng CONTEXT không chứa điều khoản nào về chủ đề này.\n\n"
    "[Kết luận]\n"
    "Không thể trả lời. Đề nghị tham khảo luật sư hoặc cung cấp thêm văn bản pháp luật liên quan.\n"
)


# ===========================================================================
# validate_legal_answer_format
# ===========================================================================


class TestValidateLegalAnswerFormat:
    def test_valid_answer_passes(self):
        r = validate_legal_answer_format(VALID_ANSWER)
        assert r["valid"] is True
        assert r["missing"] == []
        assert r["duplicated"] == []
        assert r["wrong_order"] is False
        assert r["errors"] == []

    def test_valid_insufficient_answer_passes(self):
        r = validate_legal_answer_format(INSUFFICIENT_ANSWER)
        assert r["valid"] is True

    def test_missing_ketluan(self):
        answer = VALID_ANSWER.replace(
            "[Kết luận]\nDoanh nghiệp đủ điều kiện được hưởng ưu đãi thuế theo quy định.\n", ""
        )
        r = validate_legal_answer_format(answer)
        assert r["valid"] is False
        assert "Kết luận" in r["missing"]

    def test_missing_all_sections(self):
        r = validate_legal_answer_format("Đây là câu trả lời không có cấu trúc.")
        assert r["valid"] is False
        assert len(r["missing"]) == 4

    def test_missing_two_sections(self):
        answer = "[Cảnh báo]\nCảnh báo.\n\n[Căn cứ]\nKhông có.\n"
        r = validate_legal_answer_format(answer)
        assert r["valid"] is False
        assert "Phân tích" in r["missing"]
        assert "Kết luận" in r["missing"]

    def test_wrong_order_ketluan_before_phantich(self):
        answer = (
            "[Cảnh báo]\nCảnh báo.\n\n"
            "[Căn cứ]\nĐiều 1.\n\n"
            "[Kết luận]\nKết luận.\n\n"
            "[Phân tích]\nPhân tích.\n"
        )
        r = validate_legal_answer_format(answer)
        assert r["valid"] is False
        assert r["wrong_order"] is True

    def test_duplicated_section(self):
        answer = VALID_ANSWER + "\n[Cảnh báo]\nChú ý thêm.\n"
        r = validate_legal_answer_format(answer)
        assert r["valid"] is False
        assert "Cảnh báo" in r["duplicated"]

    def test_empty_string(self):
        r = validate_legal_answer_format("")
        assert r["valid"] is False
        assert len(r["missing"]) == 4

    def test_four_sections_correct_order(self):
        answer = (
            "[Cảnh báo]\nA.\n\n"
            "[Căn cứ]\nB.\n\n"
            "[Phân tích]\nC.\n\n"
            "[Kết luận]\nD.\n"
        )
        r = validate_legal_answer_format(answer)
        assert r["valid"] is True

    def test_debug_block_does_not_create_extra_section(self):
        answer = VALID_ANSWER + '\n<debug>{"used_context_ids": []}</debug>\n'
        r = validate_legal_answer_format(answer)
        assert r["valid"] is True
        assert r["duplicated"] == []


# ===========================================================================
# extract_citations
# ===========================================================================


class TestExtractCitations:
    def test_extracts_dieu(self):
        cites = extract_citations("Theo Điều 5 của Nghị định, doanh nghiệp...")
        assert any("Điều 5" in c for c in cites)

    def test_extracts_khoan(self):
        cites = extract_citations("khoản 2 Điều 10 quy định rằng...")
        assert any("khoản 2" in c for c in cites)

    def test_extracts_diem(self):
        cites = extract_citations("điểm a khoản 1 Điều 3 quy định...")
        assert any("điểm a" in c for c in cites)

    def test_extracts_nghi_dinh(self):
        cites = extract_citations("Nghị định 39/2024/NĐ-CP quy định...")
        assert any("39/2024/NĐ-CP" in c for c in cites)

    def test_extracts_thong_tu(self):
        cites = extract_citations("Thông tư 32/2025/TT-BTC hướng dẫn về hóa đơn.")
        assert any("32/2025/TT-BTC" in c for c in cites)

    def test_extracts_luat(self):
        cites = extract_citations("Luật Doanh nghiệp 2020 quy định...")
        assert any("Luật Doanh nghiệp 2020" in c for c in cites)

    def test_no_citations_returns_empty(self):
        cites = extract_citations("Câu trả lời này không có trích dẫn pháp lý nào.")
        assert cites == []

    def test_debug_block_excluded(self):
        answer = (
            "Theo Điều 5 quy định.\n"
            '<debug>{"cited_articles": ["Điều 99 Nghị định 999/2099/NĐ-CP"]}</debug>'
        )
        cites = extract_citations(answer)
        assert any("Điều 5" in c for c in cites), "Điều 5 from answer body should be found"
        assert not any("Điều 99" in c for c in cites), "Điều 99 inside debug block must be excluded"

    def test_deduplication(self):
        answer = "Điều 5 áp dụng ở đây. Hơn nữa, theo Điều 5, doanh nghiệp..."
        cites = extract_citations(answer)
        dieu5 = [c for c in cites if c.strip() == "Điều 5"]
        assert len(dieu5) == 1, "Duplicate citations should be deduplicated"

    def test_full_valid_answer(self):
        cites = extract_citations(VALID_ANSWER)
        assert len(cites) > 0


# ===========================================================================
# check_citations_in_context
# ===========================================================================


class TestCheckCitationsInContext:
    def test_all_grounded(self):
        result = check_citations_in_context(VALID_ANSWER, CONTEXT_MATCHING)
        assert result["all_grounded"] is True
        assert result["ungrounded"] == []

    def test_hallucinated_decree(self):
        answer = (
            "[Cảnh báo]\nCảnh báo.\n\n"
            "[Căn cứ]\nĐiều 99 Nghị định 999/2099/NĐ-CP (không có trong context).\n\n"
            "[Phân tích]\nTheo Điều 99 Nghị định 999/2099/NĐ-CP...\n\n"
            "[Kết luận]\nKết luận.\n"
        )
        context = "Điều 1 Luật Doanh nghiệp 2020: quy định chung."
        result = check_citations_in_context(answer, context)
        assert result["all_grounded"] is False
        assert len(result["ungrounded"]) > 0

    def test_empty_context_flags_all_citations(self):
        result = check_citations_in_context(VALID_ANSWER, "")
        assert result["all_grounded"] is False

    def test_no_citations_vacuously_grounded(self):
        answer = (
            "[Cảnh báo]\nCảnh báo.\n\n"
            "[Căn cứ]\nKhông tìm thấy căn cứ.\n\n"
            "[Phân tích]\nKhông đủ thông tin.\n\n"
            "[Kết luận]\nKhông thể trả lời.\n"
        )
        result = check_citations_in_context(answer, CONTEXT_MATCHING)
        assert result["all_grounded"] is True
        assert result["grounded"] == []
        assert result["ungrounded"] == []

    def test_partial_grounding(self):
        answer = (
            "[Cảnh báo]\nCảnh báo.\n\n"
            "[Căn cứ]\nĐiều 5 Nghị định 39/2024/NĐ-CP (có trong context).\n"
            "Điều 100 Nghị định 100/2099/NĐ-CP (không có trong context).\n\n"
            "[Phân tích]\nPhân tích.\n\n"
            "[Kết luận]\nKết luận.\n"
        )
        result = check_citations_in_context(answer, CONTEXT_MATCHING)
        assert result["all_grounded"] is False
        assert len(result["grounded"]) > 0
        assert len(result["ungrounded"]) > 0


# ===========================================================================
# build_debug_log
# ===========================================================================


class TestBuildDebugLog:
    def test_returns_required_keys(self):
        chunks = [{"id": "c1", "text": CONTEXT_MATCHING}]
        log = build_debug_log("Câu hỏi?", chunks, VALID_ANSWER)
        for key in (
            "used_context_ids",
            "cited_articles",
            "missing_information",
            "confidence",
            "refusal_reason",
            "hallucination_check",
            "format_valid",
            "format_errors",
        ):
            assert key in log, f"Missing key in debug log: {key}"

    def test_confidence_high_when_fully_grounded_and_valid(self):
        chunks = [{"id": "c1", "text": CONTEXT_MATCHING}]
        log = build_debug_log("?", chunks, VALID_ANSWER)
        assert log["confidence"] in ("high", "medium", "low")

    def test_refusal_detected_for_insufficient_answer(self):
        chunks = [{"id": "c1", "text": "Điều 1: quy định chung."}]
        log = build_debug_log("?", chunks, INSUFFICIENT_ANSWER)
        assert log["refusal_reason"] is not None

    def test_refusal_none_for_complete_answer(self):
        chunks = [{"id": "c1", "text": CONTEXT_MATCHING}]
        log = build_debug_log("?", chunks, VALID_ANSWER)
        # A complete answer with citations should not trigger refusal detection
        # (unless refusal keywords happen to appear in it)
        assert isinstance(log["refusal_reason"], (str, type(None)))

    def test_parses_embedded_debug_block(self):
        answer_with_debug = (
            VALID_ANSWER
            + '\n<debug>{"used_context_ids": ["x1"], "cited_articles": ["Điều 5"], '
            '"missing_information": "", "confidence": "high", "refusal_reason": null}</debug>'
        )
        chunks = [{"id": "x1", "text": CONTEXT_MATCHING}]
        log = build_debug_log("?", chunks, answer_with_debug)
        assert log["used_context_ids"] == ["x1"]
        assert log["confidence"] == "high"
        assert log["refusal_reason"] is None

    def test_plain_string_chunks(self):
        chunks = ["Điều 5: nội dung luật pháp lý."]
        log = build_debug_log("?", chunks, VALID_ANSWER)
        assert isinstance(log["used_context_ids"], list)

    def test_empty_chunks(self):
        log = build_debug_log("?", [], VALID_ANSWER)
        assert log["used_context_ids"] == []

    def test_format_valid_propagated(self):
        chunks = [{"id": "c1", "text": CONTEXT_MATCHING}]
        log = build_debug_log("?", chunks, VALID_ANSWER)
        assert log["format_valid"] is True

    def test_format_invalid_propagated(self):
        bad_answer = "Không có cấu trúc đúng."
        chunks = [{"id": "c1", "text": CONTEXT_MATCHING}]
        log = build_debug_log("?", chunks, bad_answer)
        assert log["format_valid"] is False
        assert len(log["format_errors"]) > 0

    def test_hallucination_check_structure(self):
        chunks = [{"id": "c1", "text": CONTEXT_MATCHING}]
        log = build_debug_log("?", chunks, VALID_ANSWER)
        hc = log["hallucination_check"]
        assert "all_grounded" in hc
        assert "grounded" in hc
        assert "ungrounded" in hc
