import unittest

from ai_builder.output_parser import parse_answer


class OutputParserTests(unittest.TestCase):
    def test_extracts_unique_sorted_citations(self) -> None:
        parsed = parse_answer("Kết luận [2], căn cứ thêm [1] và [2].")
        self.assertEqual(parsed.citation_numbers, [1, 2])


if __name__ == "__main__":
    unittest.main()
