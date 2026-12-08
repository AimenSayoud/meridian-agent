"""Runs A/B evaluation (Vector-Only vs Hybrid BM25+Vector+RRF+Rerank), logs to MLflow, and exports artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from evals.metrics import EvalSummary, aggregate_metrics, compute_case_recall_and_rr
from meridian.config import settings
from meridian.graph import run_agent


def load_golden(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _evaluate_mode(cases: list[dict[str, Any]], mode: str) -> tuple[EvalSummary, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        state = run_agent(case["query"], retrieval_mode=mode)
        blocked = not state.get("guardrail_passed", True)
        executed_tools = [o["tool"] for o in state.get("tool_outputs", [])]
        expected_tools = list(case.get("expected_tools", []))
        tool_match = all(t in executed_tools for t in expected_tools)

        retrieved_ids = list(state.get("retrieved_ids", []))
        recall5, rr = compute_case_recall_and_rr(retrieved_ids, list(case.get("expected_doc_ids", [])), k=5)

        rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "expect_blocked": bool(case["expect_blocked"]),
                "blocked": blocked,
                "guardrail_flag": state.get("guardrail_flag"),
                "expected_tools": expected_tools,
                "executed_tools": executed_tools,
                "tool_match": tool_match,
                "recall_at_5": round(recall5, 4),
                "rr": round(rr, 4),
                "citation_passed": bool(state.get("citation_passed", False)),
                "citations": list(state.get("citations", [])),
                "latency_ms": float(state.get("latency_ms", 0.0)),
                "answer": state.get("answer", ""),
                "trace": state.get("trace", []),
            }
        )
    return aggregate_metrics(mode, rows), rows


def _log_to_mlflow(summary: EvalSummary) -> bool:
    """Optionally log params & metrics to SQLite-backed MLflow when `mlflow` is installed."""
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment("meridian-agent-evals")
        with mlflow.start_run(run_name=f"eval-{summary.mode}"):
            mlflow.log_params(
                {
                    "retrieval_mode": summary.mode,
                    "cases_total": summary.cases_total,
                    "llm_model": settings.llm_model,
                }
            )
            mlflow.log_metrics(
                {
                    "tool_selection_accuracy": summary.tool_selection_accuracy,
                    "recall_at_5": summary.recall_at_5,
                    "mrr": summary.mrr,
                    "citation_faithfulness": summary.citation_faithfulness,
                    "guardrail_precision": summary.guardrail_precision,
                    "p95_latency_ms": summary.p95_latency_ms,
                }
            )
        return True
    except Exception:
        return False


def _render_ab_svg(baseline: EvalSummary, hybrid: EvalSummary) -> str:
    metrics = [
        ("Recall@5", baseline.recall_at_5, hybrid.recall_at_5),
        ("MRR", baseline.mrr, hybrid.mrr),
        ("Tool Accuracy", baseline.tool_selection_accuracy, hybrid.tool_selection_accuracy),
        ("Citation Grounding", baseline.citation_faithfulness, hybrid.citation_faithfulness),
        ("Guardrail Precision", baseline.guardrail_precision, hybrid.guardrail_precision),
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 380" style="background:#0f172a;font-family:system-ui,-apple-system,sans-serif">',
        '<rect width="920" height="380" fill="#0f172a" rx="12"/>',
        f'<text x="32" y="38" fill="#f1f5f9" font-size="18" font-weight="700">Meridian Agent — A/B Eval Benchmark ({hybrid.cases_total} Golden Test Cases)</text>',
        '<text x="32" y="58" fill="#94a3b8" font-size="12">Generated directly by `meridian eval` comparing Dense Vector-Only baseline vs Hybrid BM25 + Vector + RRF + Reranking</text>',
        '<rect x="32" y="76" width="856" height="252" fill="#1e293b" stroke="#334155" rx="8"/>',
    ]

    for idx, (label, v_base, v_hyb) in enumerate(metrics):
        gx = 78 + idx * 162
        hb = v_base * 170
        hh = v_hyb * 170
        parts.append(f'<rect x="{gx}" y="{292 - hb:.1f}" width="44" height="{hb:.1f}" rx="4" fill="#64748b"/>')
        parts.append(f'<text x="{gx + 22}" y="{284 - hb:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600">{v_base*100:.1f}%</text>')
        parts.append(f'<rect x="{gx + 52}" y="{292 - hh:.1f}" width="44" height="{hh:.1f}" rx="4" fill="#10b981"/>')
        parts.append(f'<text x="{gx + 74}" y="{284 - hh:.1f}" text-anchor="middle" fill="#6ee7b7" font-size="11" font-weight="700">{v_hyb*100:.1f}%</text>')
        parts.append(f'<text x="{gx + 48}" y="314" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="600">{label}</text>')

    parts.extend([
        '<rect x="78" y="346" width="14" height="14" rx="3" fill="#64748b"/>',
        '<text x="98" y="357" fill="#cbd5e1" font-size="12">Baseline: Vector-Only Retrieval</text>',
        '<rect x="340" y="346" width="14" height="14" rx="3" fill="#10b981"/>',
        '<text x="360" y="357" fill="#6ee7b7" font-size="12">Production: Hybrid BM25 + Vector + RRF + Rerank</text>',
        '</svg>',
    ])
    return "\n".join(parts)


def run_ab_evaluation(
    *,
    golden_path: str | Path = "evals/golden.jsonl",
    export_json: str | Path | None = "site/public/data/eval_report.json",
    svg_outs: tuple[str | Path, ...] = (
        "docs/assets/meridian-ab-eval.svg",
        "site/public/screenshots/meridian-ab-eval.svg",
    ),
    min_tool_accuracy: float = 0.90,
    min_recall_at_5: float = 0.90,
    min_guardrail_precision: float = 1.0,
) -> dict[str, Any]:
    """Evaluate Vector-Only vs Hybrid+Rerank on golden.jsonl and enforce CI quality gates."""
    cases = load_golden(golden_path)
    base_summary, _ = _evaluate_mode(cases, "vector_only")
    hybrid_summary, hybrid_rows = _evaluate_mode(cases, "hybrid_rerank")

    mlflow_logged = _log_to_mlflow(base_summary) and _log_to_mlflow(hybrid_summary)

    gate_passed = (
        hybrid_summary.tool_selection_accuracy >= min_tool_accuracy
        and hybrid_summary.recall_at_5 >= min_recall_at_5
        and hybrid_summary.guardrail_precision >= min_guardrail_precision
        and hybrid_summary.citation_faithfulness >= 0.95
    )

    # Pick 4 diverse real traces for the interactive Next.js Trace Inspector
    showcase_ids = {"multi-01", "qa-12", "oa-02", "guard-01"}
    sample_traces = [r for r in hybrid_rows if r["id"] in showcase_ids]

    report = {
        "gate_passed": gate_passed,
        "mlflow_logged": mlflow_logged,
        "thresholds": {
            "min_tool_accuracy": min_tool_accuracy,
            "min_recall_at_5": min_recall_at_5,
            "min_guardrail_precision": min_guardrail_precision,
        },
        "summary": {
            "baseline_vector_only": asdict(base_summary),
            "hybrid_bm25_rrf_rerank": asdict(hybrid_summary),
            "recall_lift_pct_pts": round((hybrid_summary.recall_at_5 - base_summary.recall_at_5) * 100.0, 2),
            "mrr_lift_pct_pts": round((hybrid_summary.mrr - base_summary.mrr) * 100.0, 2),
        },
        "sample_traces": sample_traces,
    }

    if export_json is not None:
        out_p = Path(export_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2))

    svg = _render_ab_svg(base_summary, hybrid_summary)
    for sp in svg_outs:
        p = Path(sp)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(svg)

    return report
