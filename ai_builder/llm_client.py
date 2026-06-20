from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from typing import Protocol


class LLMClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str: ...


@dataclass(slots=True)
class OpenAICompatibleClient:
    api_key: str
    model: str
    base_url: str = "https://api.openai.com/v1"
    timeout: int = 60

    def complete(self, messages: list[dict[str, str]]) -> str:
        payload = json.dumps({"model": self.model, "messages": messages, "temperature": 0}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=payload,
            method="POST",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])


class ExtractiveFallbackClient:
    """Safe local fallback used when no external LLM is configured."""

    def complete(self, messages: list[dict[str, str]]) -> str:
        prompt = messages[-1]["content"] if messages else ""
        marker = "NGỮ CẢNH PHÁP LÝ:\n"
        context = prompt.split(marker, 1)[-1] if marker in prompt else ""
        excerpt = context[:1600].strip()
        return (
            "Chưa cấu hình mô hình sinh câu trả lời. Dưới đây là căn cứ truy xuất để kiểm tra:\n\n"
            f"{excerpt}"
        )
