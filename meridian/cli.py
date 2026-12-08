"""CLI entrypoint for meridian-agent (`meridian ask`, `meridian eval`, `meridian mcp-serve`)."""

from __future__ import annotations

import argparse
import json
import sys

from meridian.graph import run_agent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="meridian",
        description="Meridian Agent CLI — LangGraph + MCP scientific assistant & automated eval harness.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ask = sub.add_parser("ask", help="Run a single query through the LangGraph agent")
    p_ask.add_argument("query")
    p_ask.add_argument("--mode", default="hybrid_rerank", choices=["vector_only", "bm25_only", "hybrid_rrf", "hybrid_rerank"])

    p_eval = sub.add_parser("eval", help="Run A/B evaluation suite (Vector-Only vs Hybrid+Rerank) & CI gate")
    p_eval.add_argument("--golden", default="evals/golden.jsonl")
    p_eval.add_argument("--export-json", default="site/public/data/eval_report.json")
    p_eval.add_argument("--min-tool-acc", type=float, default=0.90)
    p_eval.add_argument("--min-recall5", type=float, default=0.90)
    p_eval.add_argument("--min-guardrail", type=float, default=1.0)

    sub.add_parser("mcp-serve", help="Start the standalone MCP tool server over stdio")

    args = parser.parse_args(argv)

    if args.cmd == "ask":
        state = run_agent(args.query, retrieval_mode=args.mode)
        print(json.dumps(state, indent=2, default=str))
        return 0

    if args.cmd == "eval":
        from evals.run_eval import run_ab_evaluation

        report = run_ab_evaluation(
            golden_path=args.golden,
            export_json=args.export_json,
            min_tool_accuracy=args.min_tool_acc,
            min_recall_at_5=args.min_recall5,
            min_guardrail_precision=args.min_guardrail,
        )
        print(json.dumps(report["summary"], indent=2))
        return 0 if report["gate_passed"] else 1

    if args.cmd == "mcp-serve":
        from mcp_server.server import mcp

        mcp.run()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
