"""Stateful LangGraph workflow: input_guard -> router -> execute_tools -> synthesize -> verify_citations."""

from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from mcp_server.server import run_knowledge_retrieve, run_openalex_search, run_stac_search
from meridian.config import settings
from meridian.guardrails import check_input_guardrails, verify_citations
from meridian.llm import DeterministicAgentLLM, LLMClient
from meridian.retrieval import HybridRetriever


class AgentState(TypedDict, total=False):
    query: str
    retrieval_mode: str
    max_steps: int
    steps: int
    guardrail_passed: bool
    guardrail_flag: str | None
    planned_tools: list[dict[str, Any]]
    tool_outputs: list[dict[str, Any]]
    retrieved_ids: list[str]
    answer: str
    citations: list[str]
    citation_passed: bool
    trace: list[dict[str, Any]]
    latency_ms: float


def build_agent_graph(
    *,
    llm: LLMClient | None = None,
    retriever: HybridRetriever | None = None,
):
    """Compile the stateful LangGraph StateGraph for Meridian Agent."""
    client = llm or DeterministicAgentLLM()
    ret = retriever or HybridRetriever()

    def input_guard_node(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        check = check_input_guardrails(state["query"])
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "input_guard",
                "status": "passed" if check.allowed else "blocked",
                "flag": check.flag,
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        )
        if not check.allowed:
            return {
                "guardrail_passed": False,
                "guardrail_flag": check.flag,
                "answer": check.reason or "Request blocked by input guardrail.",
                "citations": [],
                "citation_passed": True,
                "steps": state.get("steps", 0) + 1,
                "trace": trace,
            }
        return {
            "guardrail_passed": True,
            "guardrail_flag": None,
            "steps": state.get("steps", 0) + 1,
            "trace": trace,
        }

    def router_node(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        planned = client.select_tools(state["query"])
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "router",
                "tools_selected": [c["tool"] for c in planned],
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        )
        return {
            "planned_tools": planned,
            "steps": state.get("steps", 0) + 1,
            "trace": trace,
        }

    def execute_tools_node(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        mode = state.get("retrieval_mode", "hybrid_rerank")
        outputs: list[dict[str, Any]] = []
        retrieved_ids: list[str] = []
        trace = list(state.get("trace", []))

        for call in state.get("planned_tools", []):
            tool_name = call["tool"]
            args = dict(call.get("args", {}))
            if tool_name == "knowledge_retrieve":
                res = run_knowledge_retrieve(
                    args.get("query", state["query"]),
                    top_k=int(args.get("top_k", 4)),
                    mode=mode,
                    retriever=ret,
                )
            elif tool_name == "stac_search":
                res = run_stac_search(
                    args.get("region", state["query"]),
                    sensor=str(args.get("sensor", "any")),
                    max_cloud_pct=float(args.get("max_cloud_pct", 35.0)),
                )
            elif tool_name == "openalex_search":
                res = run_openalex_search(
                    args.get("topic", state["query"]),
                    limit=int(args.get("limit", 3)),
                )
            else:
                res = []

            outputs.append({"tool": tool_name, "args": args, "results": res})
            for item in res:
                if "source_id" in item and item["source_id"] not in retrieved_ids:
                    retrieved_ids.append(item["source_id"])

        trace.append(
            {
                "node": "mcp_tools",
                "executed": [o["tool"] for o in outputs],
                "sources_count": len(retrieved_ids),
                "source_ids": retrieved_ids[:6],
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        )
        return {
            "tool_outputs": outputs,
            "retrieved_ids": retrieved_ids,
            "steps": state.get("steps", 0) + 1,
            "trace": trace,
        }

    def synthesize_node(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        answer = client.synthesize(state["query"], state.get("tool_outputs", []))
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "synthesize",
                "model": client.model_name,
                "answer_chars": len(answer),
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        )
        return {
            "answer": answer,
            "steps": state.get("steps", 0) + 1,
            "trace": trace,
        }

    def verify_citations_node(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        allowed = set(state.get("retrieved_ids", []))
        ver = verify_citations(state.get("answer", ""), allowed, require_at_least_one=bool(allowed))
        answer = state.get("answer", "")
        if not ver.passed:
            answer = (
                "Groundedness verification rejected an unverified citation. "
                f"Available verified sources: {sorted(allowed)}."
            )
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "verify_citations",
                "passed": ver.passed,
                "cited_ids": list(ver.cited_ids),
                "ungrounded_ids": list(ver.ungrounded_ids),
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        )
        return {
            "answer": answer,
            "citations": list(ver.cited_ids) if ver.passed else [],
            "citation_passed": ver.passed,
            "steps": state.get("steps", 0) + 1,
            "trace": trace,
        }

    def route_after_guard(state: AgentState) -> str:
        if not state.get("guardrail_passed", False):
            return END
        if state.get("steps", 0) >= state.get("max_steps", settings.max_agent_steps):
            return END
        return "router"

    builder = StateGraph(AgentState)
    builder.add_node("input_guard", input_guard_node)
    builder.add_node("router", router_node)
    builder.add_node("execute_tools", execute_tools_node)
    builder.add_node("synthesize", synthesize_node)
    builder.add_node("verify_citations", verify_citations_node)

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges("input_guard", route_after_guard, {"router": "router", END: END})
    builder.add_edge("router", "execute_tools")
    builder.add_edge("execute_tools", "synthesize")
    builder.add_edge("synthesize", "verify_citations")
    builder.add_edge("verify_citations", END)

    return builder.compile()


def run_agent(
    query: str,
    *,
    retrieval_mode: str = "hybrid_rerank",
    max_steps: int | None = None,
    llm: LLMClient | None = None,
    retriever: HybridRetriever | None = None,
) -> AgentState:
    """Invoke the compiled LangGraph agent and return full state including latency_ms & trace."""
    graph = build_agent_graph(llm=llm, retriever=retriever)
    t0 = time.perf_counter()
    final: AgentState = graph.invoke(
        {
            "query": query,
            "retrieval_mode": retrieval_mode,
            "max_steps": max_steps or settings.max_agent_steps,
            "steps": 0,
            "trace": [],
        }
    )
    final["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return final
