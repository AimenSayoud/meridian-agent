"""Pydantic v2 contracts for chat queries, trace events, and eval summaries."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    retrieval_mode: Literal["vector_only", "bm25_only", "hybrid_rrf", "hybrid_rerank"] = "hybrid_rerank"


class ChatResponse(BaseModel):
    query: str
    answer: str
    guardrail_passed: bool
    guardrail_flag: str | None = None
    citations: list[str]
    citation_passed: bool
    latency_ms: float
    trace: list[dict[str, Any]]
