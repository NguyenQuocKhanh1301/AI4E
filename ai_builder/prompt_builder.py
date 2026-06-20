from __future__ import annotations

from pathlib import Path


class PromptBuilder:
    def __init__(self, system_path: str | Path, answer_path: str | Path) -> None:
        self.system_prompt = Path(system_path).read_text(encoding="utf-8").strip()
        self.answer_template = Path(answer_path).read_text(encoding="utf-8").strip()

    def messages(self, question: str, context: str) -> list[dict[str, str]]:
        user = self.answer_template.replace("{{question}}", question).replace("{{context}}", context)
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user}]
