"""FastAPI entry point for searching a local document collection."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, field_validator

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


def create_app(corpus_dir: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        directory = corpus_dir or Path(os.environ.get("EVIDENCEBENCH_CORPUS", SAMPLE_CORPUS))
        app.state.index = SearchIndex.from_directory(directory)
        yield

    app = FastAPI(
        title="EvidenceBench",
        description="Search a local document collection and retrieve ranked, citable passages.",
        version="0.1.0",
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

    return app


app = create_app()
