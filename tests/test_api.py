import unittest

from fastapi.testclient import TestClient

from app.api import app, pipeline_dependency


class FakePipeline:
    def retrieve(self, question, top_k=8, include_expired=None):
        return [{"chunk_id": "x", "text": "Điều 1", "citation": "Luật X", "metadata": {}}]

    def answer(self, question, top_k=8, include_expired=None):
        return {"answer": "Trả lời [1].", "citations": ["Luật X"], "contexts": self.retrieve(question), "safety": {"safe": True, "warnings": []}}


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        app.dependency_overrides[pipeline_dependency] = lambda: FakePipeline()
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls) -> None:
        app.dependency_overrides.clear()

    def test_health(self) -> None:
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_retrieve(self) -> None:
        response = self.client.post("/retrieve", json={"question": "Quy định là gì?", "top_k": 3})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["contexts"][0]["chunk_id"], "x")

    def test_answer(self) -> None:
        response = self.client.post("/answer", json={"question": "Quy định là gì?"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["safety"]["safe"])


if __name__ == "__main__":
    unittest.main()
