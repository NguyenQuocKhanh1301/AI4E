from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    top_k: int = Field(default=8, ge=1, le=50)
    include_expired: bool | None = None


class AnswerRequest(RetrieveRequest):
    pass


class RetrieveResponse(BaseModel):
    question: str
    contexts: list[dict[str, Any]]


class AnswerResponse(BaseModel):
    answer: str
    citations: list[str]
    contexts: list[dict[str, Any]]
    safety: dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    llm_mode: str
