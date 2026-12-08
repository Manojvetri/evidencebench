"""FastAPI entry point for searching a local document collection."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from .grounding import AnswerModel, AnswerModelError, LocalAnswerModel, VerifiedQuote, verify_quotes
from .retrieval import SearchIndex

SAMPLE_CORPUS = Path(__file__).parent / "sample_data" / "corpus"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def validate_query(cls, query: str) -> str:
        query = query.strip()
        if not query:
            raise ValueError("Query must contain non-whitespace characters.")
        return query


class Evidence(BaseModel):
    citation_id: str
    source: str
    text: str
    score: float


class SearchResponse(BaseModel):
    results: list[Evidence]


class HealthResponse(BaseModel):
    status: str
    document_count: int
    chunk_count: int


class AnswerResponse(BaseModel):
    status: Literal["answered", "insufficient_evidence"]
    evidence: list[VerifiedQuote]


def create_app(
    corpus_dir: Path | None = None, *, answer_model: AnswerModel | None = None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        directory = corpus_dir or Path(os.environ.get("EVIDENCEBENCH_CORPUS", SAMPLE_CORPUS))
        app.state.index = SearchIndex.from_directory(directory)
        model_name = os.environ.get("EVIDENCEBENCH_LOCAL_MODEL", "").strip()
        app.state.answer_model = answer_model
        if answer_model is None and model_name:
            app.state.answer_model = LocalAnswerModel(model_name)
        yield

    app = FastAPI(
        title="EvidenceBench",
        description="Search local documents and ask for answers with verified source quotes.",
        version="0.2.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> HealthResponse:
        index: SearchIndex = request.app.state.index
        return HealthResponse(
            status="ok", document_count=index.document_count, chunk_count=index.chunk_count
        )

    @app.post("/search")
    def search(payload: SearchRequest, request: Request) -> SearchResponse:
        index: SearchIndex = request.app.state.index
        return SearchResponse(
            results=[
                Evidence(
                    citation_id=hit.citation_id,
                    source=hit.source,
                    text=hit.text,
                    score=round(hit.score, 4),
                )
                for hit in index.search(payload.query, limit=payload.top_k)
            ]
        )

    @app.post("/answer", responses={503: {"description": "Local answer model unavailable"}})
    def answer(payload: SearchRequest, request: Request) -> AnswerResponse:
        index: SearchIndex = request.app.state.index
        passages = index.search(payload.query, limit=payload.top_k)
        if not passages:
            return AnswerResponse(status="insufficient_evidence", evidence=[])

        model: AnswerModel | None = request.app.state.answer_model
        if model is None:
            raise HTTPException(status_code=503, detail="Local answer model is not configured.")
        try:
            evidence = verify_quotes(model(payload.query, passages), passages)
        except AnswerModelError as error:
            raise HTTPException(status_code=503, detail="Local answer model is unavailable.") from error
        return AnswerResponse(
            status="answered" if evidence else "insufficient_evidence", evidence=evidence
        )

    return app


app = create_app()
