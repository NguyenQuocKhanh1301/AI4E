from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .context_builder import build_legal_context
from .llm_client import LLMClient
from .output_parser import parse_answer
from .prompt_builder import PromptBuilder
from .safety_checker import check_answer


class LegalAnswerPipeline:
    def __init__(self, retriever: Any, llm: LLMClient, prompts: PromptBuilder) -> None:
        self.retriever = retriever
        self.llm = llm
        self.prompts = prompts

    def retrieve(self, question: str, top_k: int = 8, include_expired: bool | None = None) -> list[dict[str, Any]]:
        return self.retriever.search(question, top_k=top_k, candidate_k=max(50, top_k * 8), include_expired=include_expired)

    def answer(self, question: str, top_k: int = 8, include_expired: bool | None = None) -> dict[str, Any]:
        contexts = self.retrieve(question, top_k=top_k, include_expired=include_expired)
        if not contexts:
            return {
                "answer": "Chưa tìm thấy đủ căn cứ pháp lý trong corpus để trả lời.",
                "contexts": [],
                "citations": [],
                "safety": {"safe": False, "warnings": ["no_legal_context"]},
            }
        rendered_context = build_legal_context(contexts)
        raw = self.llm.complete(self.prompts.messages(question, rendered_context))
        parsed = parse_answer(raw)
        safety = check_answer(parsed, len(contexts))
        citations = [contexts[number - 1].get("citation", "") for number in parsed.citation_numbers]
        return {
            "answer": parsed.answer,
            "contexts": contexts,
            "citations": citations,
            "safety": asdict(safety),
        }
