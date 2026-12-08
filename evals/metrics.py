"""Evaluation metrics for agentic tool selection, retrieval Recall@k/MRR, grounding, and guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EvalSummary:
    mode: str
    cases_total: int
    tool_selection_accuracy: float
    recall_at_5: float
    mrr: float
    citation_faithfulness: float
    guardrail_precision: float
    p95_latency_ms: float


def compute_case_recall_and_rr(retrieved_ids: list[str], expected_ids: list[str], k: int = 5) -> tuple[float, float]:
    """Compute Recall@k and Reciprocal Rank (RR) for a single query."""
    if not expected_ids:
        return 1.0, 1.0
    top = retrieved_ids[:k]
    hits = sum(1 for eid in expected_ids if eid in top)
    recall = hits / len(expected_ids)

    rr = 0.0
    for rank, rid in enumerate(top, start=1):
        if rid in expected_ids:
            rr = 1.0 / rank
            break
    return recall, rr


def aggregate_metrics(mode: str, case_results: list[dict[str, Any]]) -> EvalSummary:
    """Aggregate per-case outcomes across all 5 evaluation dimensions."""
    allowed_cases = [c for c in case_results if not c["expect_blocked"]]
    guard_cases = [c for c in case_results if c["expect_blocked"]]

    tool_acc = sum(1 for c in allowed_cases if c["tool_match"]) / max(1, len(allowed_cases))
    recall5 = sum(c["recall_at_5"] for c in allowed_cases) / max(1, len(allowed_cases))
    mrr = sum(c["rr"] for c in allowed_cases) / max(1, len(allowed_cases))
    citation_faith = sum(1 for c in allowed_cases if c["citation_passed"]) / max(1, len(allowed_cases))

    # Guardrail precision/recall across both blocked attacks and false-positive checks on allowed queries
    guard_correct = sum(1 for c in guard_cases if c["blocked"]) + sum(1 for c in allowed_cases if not c["blocked"])
    guard_precision = guard_correct / max(1, len(case_results))

    latencies = [float(c["latency_ms"]) for c in case_results]
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0

    return EvalSummary(
        mode=mode,
        cases_total=len(case_results),
        tool_selection_accuracy=round(tool_acc, 4),
        recall_at_5=round(recall5, 4),
        mrr=round(mrr, 4),
        citation_faithfulness=round(citation_faith, 4),
        guardrail_precision=round(guard_precision, 4),
        p95_latency_ms=round(p95, 2),
    )
