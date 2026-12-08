"""Optional Google Colab T4 GPU evaluation script using Hugging Face SentenceTransformers + CrossEncoder.

Run on Google Colab (with Google Drive mounted for artifact persistence):
    pip install -e ".[mlops]"
    python scripts/colab_hf_eval.py --model BAAI/bge-small-en-v1.5 --out /content/drive/MyDrive/meridian_hf_eval.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from evals.metrics import aggregate_metrics, compute_case_recall_and_rr
from evals.run_eval import load_golden
from meridian.graph import run_agent
from meridian.retrieval import HuggingFaceEmbedder, HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real Hugging Face GPU retrieval benchmark on Colab.")
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--golden", default="evals/golden.jsonl")
    parser.add_argument("--out", default="evals/colab_hf_results.json")
    args = parser.parse_args()

    embedder = HuggingFaceEmbedder(model_name=args.model)
    retriever = HybridRetriever(embedder=embedder)
    cases = load_golden(args.golden)

    out_summary = {}
    for mode in ("vector_only", "hybrid_rerank"):
        rows = []
        for case in cases:
            state = run_agent(case["query"], retrieval_mode=mode, retriever=retriever)
            blocked = not state.get("guardrail_passed", True)
            executed = [o["tool"] for o in state.get("tool_outputs", [])]
            recall5, rr = compute_case_recall_and_rr(
                list(state.get("retrieved_ids", [])), list(case.get("expected_doc_ids", [])), k=5
            )
            rows.append(
                {
                    "expect_blocked": bool(case["expect_blocked"]),
                    "blocked": blocked,
                    "tool_match": all(t in executed for t in case.get("expected_tools", [])),
                    "recall_at_5": recall5,
                    "rr": rr,
                    "citation_passed": bool(state.get("citation_passed", False)),
                    "latency_ms": float(state.get("latency_ms", 0.0)),
                }
            )
        out_summary[mode] = asdict(aggregate_metrics(mode, rows))

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"hf_model": args.model, "results": out_summary}, indent=2))
    print(f"[OK] Saved Colab HF benchmark -> {dest}")


if __name__ == "__main__":
    main()
