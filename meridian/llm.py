"""Provider-agnostic LLM client protocol supporting OpenAI-compatible APIs, Ollama, and deterministic CI mode."""

from __future__ import annotations

import re
from typing import Any, Protocol

import httpx

from meridian.config import settings

STAC_TRIGGERS = re.compile(
    r"\b(stac|available\s+scenes?|satellite\s+pass(es)?|cloud\s+cover\s+over|recent\s+acquisitions?|biebrza|markermeer|algiers\s+pass)\b",
    re.IGNORECASE,
)
OPENALEX_TRIGGERS = re.compile(
    r"\b(papers?|literature|publications?|citations?|authors?|journal|openalex|who\s+published|studies\s+on)\b",
    re.IGNORECASE,
)


class LLMClient(Protocol):
    """Minimal protocol for routing and grounded synthesis."""

    model_name: str

    def select_tools(self, query: str) -> list[dict[str, Any]]: ...

    def synthesize(self, query: str, tool_outputs: list[dict[str, Any]]) -> str: ...


class DeterministicAgentLLM:
    """Zero-cost, deterministic tool router and grounded synthesizer for CI and reproducible demos."""

    def __init__(self, model_name: str = "deterministic-router-v1") -> None:
        self.model_name = model_name

    def select_tools(self, query: str) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []
        if STAC_TRIGGERS.search(query):
            sensor = "sentinel-1" if "sentinel-1" in query.lower() or "sar" in query.lower() else (
                "sentinel-2" if "sentinel-2" in query.lower() else "any"
            )
            calls.append({"tool": "stac_search", "args": {"region": query, "sensor": sensor, "max_cloud_pct": 35.0}})

        if OPENALEX_TRIGGERS.search(query):
            calls.append({"tool": "openalex_search", "args": {"topic": query, "limit": 3}})

        # Always ground technical explanations in Hybrid RAG unless query is pure scene availability
        if not calls or any(
            kw in query.lower()
            for kw in (
                "how",
                "why",
                "formula",
                "difference",
                "vs",
                "explain",
                "what",
                "mask",
                "epsg",
                "scl",
                "rvi",
                "cog",
                "zarr",
                "insar",
                "mcp",
                "rrf",
                "geoid",
                "egm2008",
                "postgis",
                "mintpy",
                "isce3",
            )
        ):
            calls.append({"tool": "knowledge_retrieve", "args": {"query": query, "top_k": 4}})

        return calls

    def synthesize(self, query: str, tool_outputs: list[dict[str, Any]]) -> str:
        """Produce a concise, strictly grounded answer citing exact `[source_id]` tags from tool outputs."""
        if not tool_outputs:
            return "Insufficient retrieved evidence to answer this query safely."

        lines: list[str] = []
        used_ids: set[str] = set()
        for entry in tool_outputs:
            tool_name = entry["tool"]
            items = entry.get("results", [])
            if not items:
                continue
            top = items[0]
            sid = top["source_id"]
            if sid in used_ids:
                continue
            used_ids.add(sid)

            if tool_name == "knowledge_retrieve":
                lines.append(f"{top['snippet']} [{sid}]")
                if len(items) > 1 and items[1]["source_id"] not in used_ids:
                    sec = items[1]
                    used_ids.add(sec["source_id"])
                    lines.append(f"Related technical detail ({sec['title']}): {sec['snippet']} [{sec['source_id']}]")
            elif tool_name == "stac_search":
                lines.append(
                    f"STAC availability: {top['summary']} (acquired {top['acquired_at']}, cloud {top['cloud_pct']}%) [{sid}]."
                )
            elif tool_name == "openalex_search":
                lines.append(
                    f"Literature reference: {top['title']} ({top.get('year', 'n.d.')}) — {top['summary']} [{sid}]."
                )

        return " ".join(lines) if lines else "No verifiable sources found in tool outputs."


class OpenAICompatibleLLM(DeterministicAgentLLM):
    """Optional live OpenAI / Gemini / Ollama chat-completions synthesizer using deterministic tool schemas."""

    def __init__(self, base_url: str, api_key: str, model_name: str) -> None:
        super().__init__(model_name=model_name)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def synthesize(self, query: str, tool_outputs: list[dict[str, Any]]) -> str:
        context_lines = []
        for entry in tool_outputs:
            for item in entry.get("results", [])[:3]:
                snippet = item.get("snippet") or item.get("summary") or ""
                context_lines.append(f"[{item['source_id']}] {snippet}")

        prompt = (
            "Answer the scientific/EO question using ONLY the provided sources. "
            "Cite every factual sentence with its exact [source_id] tag. Do not invent facts.\n\n"
            "Sources:\n" + "\n".join(context_lines) + f"\n\nQuestion: {query}"
        )
        try:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json={
                    "model": self.model_name,
                    "temperature": 0.0,
                    "messages": [
                        {"role": "system", "content": "You are a precise scientific EO assistant."},
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=25.0,
            )
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"]).strip()
        except Exception:
            return super().synthesize(query, tool_outputs)


def build_llm_client() -> LLMClient:
    if settings.llm_provider in ("openai", "ollama") and settings.llm_base_url:
        return OpenAICompatibleLLM(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model_name=settings.llm_model,
        )
    return DeterministicAgentLLM(model_name=settings.llm_model)
