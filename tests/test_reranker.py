import unittest

from r2ai_retriever.effective_policy import filter_effective_documents


class EffectivePolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [
            {"chunk_id": "old", "metadata": {"doc_number": "1/2020/QH14", "effective_status": "Hết hiệu lực toàn bộ"}},
            {"chunk_id": "new", "metadata": {"doc_number": "2/2025/QH15", "effective_status": "Còn hiệu lực"}},
        ]

    def test_current_query_excludes_fully_expired_document(self) -> None:
        self.assertEqual([row["chunk_id"] for row in filter_effective_documents("quy định hiện hành", self.rows)], ["new"])

    def test_explicit_document_number_keeps_expired_document(self) -> None:
        kept = filter_effective_documents("Điều 1 của 1/2020/QH14", self.rows)
        self.assertEqual({row["chunk_id"] for row in kept}, {"old", "new"})

    def test_historical_query_keeps_expired_document(self) -> None:
        self.assertEqual(len(filter_effective_documents("quy định trước đây", self.rows)), 2)


if __name__ == "__main__":
    unittest.main()
