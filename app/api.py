from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException

from ai_builder.pipeline import LegalAnswerPipeline

from .dependencies import Settings, get_pipeline, get_settings
from .schemas import AnswerRequest, AnswerResponse, HealthResponse, RetrieveRequest, RetrieveResponse


app = FastAPI(title="R2AI Legal Assistant", version="0.1.0")


def pipeline_dependency() -> LegalAnswerPipeline:
    try:
        return get_pipeline()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(
        status="ok" if settings.index_ready else "degraded",
        index_ready=settings.index_ready,
        llm_mode=settings.llm_mode,
    )


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(request: RetrieveRequest, pipeline: LegalAnswerPipeline = Depends(pipeline_dependency)) -> RetrieveResponse:
    contexts = pipeline.retrieve(request.question, request.top_k, request.include_expired)
    return RetrieveResponse(question=request.question, contexts=contexts)


@app.post("/answer", response_model=AnswerResponse)
def answer(request: AnswerRequest, pipeline: LegalAnswerPipeline = Depends(pipeline_dependency)) -> AnswerResponse:
    return AnswerResponse(**pipeline.answer(request.question, request.top_k, request.include_expired))
