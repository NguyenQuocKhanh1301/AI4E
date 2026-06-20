from r2ai_retriever.effective_policy import filter_effective_documents, is_historical_query


ACTIVE = {"metadata": {"doc_number": "168/2025/NĐ-CP", "effective_status": "Còn hiệu lực"}}
EXPIRED = {"metadata": {"doc_number": "01/2021/NĐ-CP", "effective_status": "Hết hiệu lực toàn bộ"}}


def test_default_query_excludes_fully_expired_documents() -> None:
    assert filter_effective_documents("hỗ trợ doanh nghiệp", [ACTIVE, EXPIRED]) == [ACTIVE]


def test_historical_or_explicit_document_query_keeps_expired_documents() -> None:
    assert is_historical_query("quy định trước đây")
    assert filter_effective_documents("quy định trước đây", [ACTIVE, EXPIRED]) == [ACTIVE, EXPIRED]
    assert filter_effective_documents("Điều 5 Nghị định 01/2021/NĐ-CP", [ACTIVE, EXPIRED]) == [ACTIVE, EXPIRED]
