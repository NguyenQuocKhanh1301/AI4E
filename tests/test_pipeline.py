import tempfile
import unittest
from pathlib import Path

from ai_builder.pipeline import LegalAnswerPipeline
from ai_builder.prompt_builder import PromptBuilder


class FakeRetriever:
    def search(self, query, top_k, candidate_k, include_expired=None):
        return [{"chunk_id": "1", "text": "Điều 1. Nội dung", "citation": "Luật X, Điều 1", "metadata": {}}]


class FakeLlm:
    def complete(self, messages):
        return "Câu trả lời có căn cứ [1]."


class PipelineTests(unittest.TestCase):
    def test_answer_is_grounded_and_cited(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "system.txt").write_text("system", encoding="utf-8")
            (root / "answer.txt").write_text("{{question}}\nNGỮ CẢNH PHÁP LÝ:\n{{context}}", encoding="utf-8")
            pipeline = LegalAnswerPipeline(FakeRetriever(), FakeLlm(), PromptBuilder(root / "system.txt", root / "answer.txt"))
            result = pipeline.answer("Câu hỏi?")
        self.assertTrue(result["safety"]["safe"])
        self.assertEqual(result["citations"], ["Luật X, Điều 1"])


if __name__ == "__main__":
    unittest.main()
