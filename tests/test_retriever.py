from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from r2ai_retriever.chinhphu_crawler import ChinhPhuCrawler
from r2ai_retriever.content_quality import assess_content_html
from r2ai_retriever.corpus import chunks_from_detail, prepare_corpus
from r2ai_retriever.dense_chroma import _flat_metadata
from r2ai_retriever.hybrid import HybridRetriever
from r2ai_retriever.io_utils import write_json
from r2ai_retriever.law_parser import parse_articles, split_article_to_units
from r2ai_retriever.text import tokenize
from r2ai_retriever.vbpl_gateway import VbplGatewayClient


def _detail(content_html: str, doc_number: str = "59/2010/QH12") -> dict:
    return {
        "doc_id": "chinhphu-98755",
        "thuoc_tinh": {
            "so_hieu": doc_number,
            "ten_van_ban": "Luật kiểm thử",
            "url_chi_tiet": "https://vanban.chinhphu.vn/?docid=98755",
        },
        "noi_dung": {"content_html": content_html},
    }


class RetrieverRegressionTests(unittest.TestCase):
    def test_chinhphu_98755_is_scoped_to_document_body(self) -> None:
        raw = """
        <html><body>
          <div id="block_detail">
            <p>59/2010/QH12</p><p>Chương I</p>
            <p><b>Điều 1. Phạm vi điều chỉnh</b></p><p>1. Nội dung hợp lệ.</p>
            <p><b>Điều 51. Hướng dẫn thi hành</b></p><p>Chính phủ hướng dẫn thi hành.</p>
          </div>
          <div class="Content">Các văn bản khác</div>
          <script>document.createElement('a'); $('#block_detail').hide();</script>
          <style>.col1 { color: red; }</style>
          <footer>Cổng Thông tin điện tử Chính phủ</footer>
        </body></html>
        """
        crawler = object.__new__(ChinhPhuCrawler)
        content_html = crawler._extract_inline_content(raw, "Luật kiểm thử")
        chunks = chunks_from_detail(_detail(content_html))
        article_51 = next(chunk for chunk in chunks if ":dieu:51" in chunk.chunk_id)
        self.assertNotIn("block_detail", article_51.text)
        self.assertNotIn(".col1", article_51.text)
        self.assertNotIn("Cổng Thông tin", article_51.text)
        self.assertLessEqual(len(article_51.text), 1800)

    def test_wrong_gateway_body_for_125_is_rejected(self) -> None:
        wrong = """
        <html><body><p>Số: 29/CP-KTTH</p>
        <p>V/v đính chính Nghị định số 125/2020/NĐ-CP.</p>
        <p>2. Tại tên Điều 29 Nghị định số 125/2020/NĐ-CP viết là...</p>
        </body></html>
        """
        assessment = assess_content_html(wrong, "125/2020/NĐ-CP")
        self.assertFalse(assessment.valid)
        self.assertIn("no_article_headings", assessment.reasons)

    def test_gateway_does_not_overwrite_with_invalid_exact_candidate(self) -> None:
        class FakeGateway(VbplGatewayClient):
            def search_by_doc_number(self, doc_number: str, page_size: int = 100):
                return [{"id": "146458", "docNum": doc_number, "title": "Nghị định 125"}]

            def fetch_detail(self, doc_id: str):
                return {
                    "id": doc_id,
                    "docNum": "125/2020/NĐ-CP",
                    "title": "Nghị định 125",
                    "documentContent": {"content": "<p>Số 29/CP-KTTH</p><p>Đính chính 125/2020/NĐ-CP</p>"},
                }

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "detail.json"
            result = FakeGateway().enrich_one({"doc_number": "125/2020/NĐ-CP"}, None, out)
            self.assertEqual(result.status, "invalid_content")
            self.assertFalse(out.exists())

    def test_standalone_clause_and_point_markers_keep_hierarchy(self) -> None:
        content = """
        <p class="prov-article">Điều 3. Giải thích từ ngữ</p>
        <p class="prov-content">1.</p><p class="prov-content">Nội dung khoản một.</p>
        <p class="prov-content">a)</p><p class="prov-content">Nội dung điểm a.</p>
        """
        article = parse_articles(content)[0]
        units = split_article_to_units(article)
        self.assertEqual(units[0]["clause"], "1")
        self.assertIsNone(units[0]["point"])
        self.assertEqual(units[1]["clause"], "1")
        self.assertEqual(units[1]["point"], "a")

    def test_section_is_reset_when_a_new_chapter_starts(self) -> None:
        content = """
        <p class="prov-chapter">Chương I</p><p class="prov-section">Mục 4</p>
        <p class="prov-article">Điều 1. Điều cũ</p><p class="prov-content">Nội dung cũ.</p>
        <p class="prov-chapter">Chương II</p>
        <p class="prov-article">Điều 2. Điều mới</p><p class="prov-content">Nội dung mới.</p>
        """
        articles = parse_articles(content)
        self.assertEqual(articles[0].section, "Mục 4")
        self.assertIsNone(articles[1].section)

    def test_long_units_are_split_and_keep_context(self) -> None:
        body = " ".join(["Nội dung quy định pháp luật."] * 300)
        content = (
            '<p class="prov-content">59/2010/QH12</p>'
            '<p class="prov-article">Điều 1. Phạm vi điều chỉnh</p>'
            f'<p class="prov-content">1. {body}</p>'
        )
        chunks = chunks_from_detail(_detail(content))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.text) <= 1800 for chunk in chunks))
        self.assertTrue(all("Điều 1. Phạm vi điều chỉnh" in chunk.text for chunk in chunks))
        self.assertTrue(all(":part:" in chunk.chunk_id for chunk in chunks))

    def test_strict_seed_coverage_fails_instead_of_claiming_complete(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            details = base / "details"
            details.mkdir()
            write_json(details / "wrong.json", _detail("<p>Không có điều luật.</p>", "125/2020/NĐ-CP"))
            write_json(base / "seeds.json", [{"doc_number": "125/2020/NĐ-CP"}])
            with self.assertRaisesRegex(ValueError, "125/2020/nđ-cp"):
                prepare_corpus(str(details), None, str(base / "chunks.jsonl"), str(base / "seeds.json"))

    def test_legal_tokenizer_keeps_full_document_number_and_article_number(self) -> None:
        tokens = tokenize("59/2010/QH12 Điều 1 điểm a")
        self.assertIn("59/2010/qh12", tokens)
        self.assertIn("1", tokens)

    def test_numbered_seed_never_falls_back_to_a_different_document(self) -> None:
        crawler = object.__new__(ChinhPhuCrawler)
        seed = {"doc_number": "40/2021/TT-BTC", "title": "Hướng dẫn thuế"}
        candidates = [{"doc_number": "94/2025/TT-BTC", "title": "Hướng dẫn thuế mới"}]
        self.assertIsNone(crawler._best_candidate(seed, candidates))

    def test_chroma_metadata_omits_unsupported_nulls(self) -> None:
        row = {
            "chunk_id": "chunk-1",
            "citation": "Điều 1",
            "metadata": {"effective_to": None, "article": "1", "relations": {"amends": []}},
        }
        flat = _flat_metadata(row)
        self.assertNotIn("effective_to", flat)
        self.assertEqual(flat["article"], "1")
        self.assertIsInstance(flat["relations"], str)

    def test_hybrid_retriever_calls_dense_and_merges_with_rrf(self) -> None:
        class FakeBm25:
            def search(self, query: str, top_k: int):
                return [{"chunk_id": "sparse", "text": "thuế", "metadata": {}, "score": 2.0}]

        def dense(query: str, top_k: int):
            return [{"chunk_id": "dense", "text": "hóa đơn", "metadata": {}, "dense_score": 0.9}]

        rows = HybridRetriever(FakeBm25(), dense_search=dense).search("thuế hóa đơn", top_k=2, candidate_k=5)
        self.assertEqual({row["chunk_id"] for row in rows}, {"sparse", "dense"})
        self.assertTrue(all("rrf_score" in row for row in rows))


if __name__ == "__main__":
    unittest.main()
