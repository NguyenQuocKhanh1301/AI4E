from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ai_builder.llm_client import ExtractiveFallbackClient, OpenAICompatibleClient
from ai_builder.pipeline import LegalAnswerPipeline
from ai_builder.prompt_builder import PromptBuilder
from r2ai_retriever.config import deep_get, load_yaml
from r2ai_retriever.hybrid import HybridRetriever


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class Settings:
    index_dir: Path
    top_k: int
    llm_api_key: str
    llm_base_url: str
    llm_model: str

    @property
    def index_ready(self) -> bool:
        return (self.index_dir / "bm25.pkl").exists()

    @property
    def llm_mode(self) -> str:
        return "openai-compatible" if self.llm_api_key else "extractive-fallback"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    config_path = Path(os.getenv("R2AI_APP_CONFIG", ROOT / "configs" / "app.yaml"))
    config = load_yaml(config_path) if config_path.exists() else {}
    return Settings(
        index_dir=Path(os.getenv("R2AI_INDEX_DIR", ROOT / str(deep_get(config, "app.index_dir", "data/indexes/bm25_chinhphu")))),
        top_k=int(os.getenv("R2AI_TOP_K", str(deep_get(config, "app.top_k", 8)))),
        llm_api_key=os.getenv("R2AI_LLM_API_KEY") or os.getenv("OPENAI_API_KEY", ""),
        llm_base_url=os.getenv("R2AI_LLM_BASE_URL", str(deep_get(config, "llm.base_url", "https://api.openai.com/v1"))),
        llm_model=os.getenv("R2AI_LLM_MODEL", str(deep_get(config, "llm.model", "gpt-4.1-mini"))),
    )


@lru_cache(maxsize=1)
def get_pipeline() -> LegalAnswerPipeline:
    settings = get_settings()
    if not settings.index_ready:
        raise RuntimeError(f"BM25 index not found at {settings.index_dir}")
    retriever = HybridRetriever.from_bm25_dir(str(settings.index_dir))
    llm = (
        OpenAICompatibleClient(settings.llm_api_key, settings.llm_model, settings.llm_base_url)
        if settings.llm_api_key
        else ExtractiveFallbackClient()
    )
    prompts = PromptBuilder(ROOT / "prompts" / "system_prompt.txt", ROOT / "prompts" / "legal_answer_prompt.txt")
    return LegalAnswerPipeline(retriever, llm, prompts)
