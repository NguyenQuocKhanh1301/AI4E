import tempfile
import unittest
from pathlib import Path

from ai_builder.prompt_builder import PromptBuilder


class PromptBuilderTests(unittest.TestCase):
    def test_renders_question_and_context(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "system.txt").write_text("system", encoding="utf-8")
            (root / "answer.txt").write_text("Q={{question}} C={{context}}", encoding="utf-8")
            messages = PromptBuilder(root / "system.txt", root / "answer.txt").messages("Câu hỏi", "Điều 1")
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Câu hỏi", messages[1]["content"])
        self.assertIn("Điều 1", messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
