"""FastAPI backend exposing synchronous JSON chat, SSE node/token streaming, and latest eval metrics."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from api.schemas import ChatRequest, ChatResponse
from mcp_server.server import list_registered_tools
from meridian.config import settings
from meridian.graph import run_agent

app = FastAPI(
    title="Meridian Agent API",
    version="0.1.0",
    description=(
        "Stateful LangGraph & MCP scientific research agent with Hybrid RAG (BM25 + pgvector + RRF), "
        "citation guardrails, SSE trace streaming, and automated MLflow eval harness."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["System"])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": settings.llm_model,
        "mcp_tools": list_registered_tools(),
    }


@app.post("/api/chat", response_model=ChatResponse, tags=["Agent"])
def chat(payload: ChatRequest) -> ChatResponse:
    state = run_agent(payload.query, retrieval_mode=payload.retrieval_mode)
    return ChatResponse(
        query=payload.query,
        answer=str(state.get("answer", "")),
        guardrail_passed=bool(state.get("guardrail_passed", False)),
        guardrail_flag=state.get("guardrail_flag"),
        citations=list(state.get("citations", [])),
        citation_passed=bool(state.get("citation_passed", False)),
        latency_ms=float(state.get("latency_ms", 0.0)),
        trace=list(state.get("trace", [])),
    )


def _sse_stream(payload: ChatRequest) -> Iterator[str]:
    state = run_agent(payload.query, retrieval_mode=payload.retrieval_mode)
    for step in state.get("trace", []):
        yield f"event: trace\ndata: {json.dumps(step)}\n\n"
    final_evt = {
        "answer": state.get("answer", ""),
        "citations": state.get("citations", []),
        "guardrail_passed": state.get("guardrail_passed", False),
        "citation_passed": state.get("citation_passed", False),
        "latency_ms": state.get("latency_ms", 0.0),
    }
    yield f"event: final\ndata: {json.dumps(final_evt)}\n\n"


@app.post("/api/chat/stream", tags=["Agent"])
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    return StreamingResponse(_sse_stream(payload), media_type="text/event-stream")


@app.get("/api/evals/latest", tags=["Evaluations"])
def latest_evals() -> dict[str, Any]:
    report_path = Path("site/public/data/eval_report.json")
    if report_path.exists():
        return json.loads(report_path.read_text())
    return {"status": "not_run", "hint": "Run `meridian eval` to generate eval_report.json"}
