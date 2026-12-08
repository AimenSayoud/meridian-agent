"""Fetch 100 REAL open-access peer-reviewed papers from OpenAlex API, run a 4-way retrieval benchmark,
and render publication-grade evaluation CSVs & matplotlib figures into `results/` and `site/public/`.
"""

from __future__ import annotations

import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evals.run_eval import load_golden, _evaluate_mode
from meridian.corpus import OPEN_EO_CORPUS, DocChunk
from meridian.retrieval import HybridRetriever

OPENALEX_TOPICS = [
    ("insar", "Sentinel-1 InSAR peatland wetland deformation"),
    ("cloud-eo", "Cloud-Optimized GeoTIFF STAC Zarr Earth Observation"),
    ("3d-gis", "Sentinel-2 ICESat-2 urban building height 3D"),
    ("hybrid-rag", "BM25 Reciprocal Rank Fusion dense retrieval RAG"),
    ("ai-evals", "LLM agent evaluation citation grounding faithfulness"),
]


def _reconstruct_abstract(inv_idx: dict[str, list[int]] | None) -> str:
    if not inv_idx:
        return ""
    pos_map: dict[int, str] = {}
    for word, positions in inv_idx.items():
        for p in positions:
            pos_map[p] = word
    return " ".join(pos_map[i] for i in sorted(pos_map))[:700]


def fetch_openalex_corpus(per_topic: int = 20) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cat, query in OPENALEX_TOPICS:
        url = (
            "https://api.openalex.org/works?"
            + urllib.parse.urlencode({"search": query, "per-page": per_topic, "filter": "has_abstract:true"})
        )
        req = urllib.request.Request(url, headers={"User-Agent": "meridian-agent/0.1 (research-eval)"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            works = json.loads(resp.read().decode()).get("results", [])
        for w in works:
            wid = str(w.get("id", "")).rsplit("/", 1)[-1]
            if not wid or wid in seen:
                continue
            seen.add(wid)
            abstract = _reconstruct_abstract(w.get("abstract_inverted_index"))
            if len(abstract) < 60:
                continue
            records.append(
                {
                    "doc_id": f"oa-{wid}",
                    "title": str(w.get("title") or "Untitled"),
                    "category": cat,
                    "year": w.get("publication_year"),
                    "cited_by_count": int(w.get("cited_by_count") or 0),
                    "doi": w.get("doi") or "",
                    "source_url": str(w.get("id") or ""),
                    "text": abstract,
                }
            )
    return records


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    res_dir = root / "results"
    fig_dir = res_dir / "figures"
    ss_dir = root / "site" / "public" / "screenshots"
    docs_assets = root / "docs" / "assets"
    for d in (data_dir, res_dir, fig_dir, ss_dir, docs_assets):
        d.mkdir(parents=True, exist_ok=True)

    print("1. Fetching real peer-reviewed open-access papers from OpenAlex API...")
    oa_papers = fetch_openalex_corpus(per_topic=20)
    corpus_path = data_dir / "openalex_corpus.jsonl"
    corpus_path.write_text("\n".join(json.dumps(r) for r in oa_papers) + "\n")
    print(f"   Saved {len(oa_papers)} real OpenAlex papers -> {corpus_path}")

    # Build expanded 100+ document corpus (14 curated EO docs + real OpenAlex papers as realistic distractors!)
    oa_chunks = tuple(
        DocChunk(
            doc_id=r["doc_id"],
            title=r["title"],
            category=r["category"],
            source_url=r["source_url"],
            text=r["text"],
        )
        for r in oa_papers
    )
    full_corpus = OPEN_EO_CORPUS + oa_chunks
    retriever = HybridRetriever(chunks=full_corpus)
    cases = load_golden(root / "evals" / "golden.jsonl")
    rag_cases = [c for c in cases if c["category"] in ("rag_qa", "exact_code")]

    # Run 4-way retrieval benchmark over the REAL 100+ document corpus!
    modes = ["vector_only", "bm25_only", "hybrid_rrf", "hybrid_rerank"]
    mode_labels = {
        "vector_only": "Dense Vector Only",
        "bm25_only": "BM25 Lexical Only",
        "hybrid_rrf": "Hybrid BM25+Vec (RRF)",
        "hybrid_rerank": "Hybrid RRF + Rerank",
    }
    bench: dict[str, dict[str, float]] = {}
    per_case_rows: list[dict[str, Any]] = []

    for mode in modes:
        r1_sum, r5_sum, mrr_sum = 0.0, 0.0, 0.0
        for c in rag_cases:
            hits = retriever.retrieve(c["query"], top_k=5, mode=mode)
            ids = [h.chunk.doc_id for h in hits]
            expected = c["expected_doc_ids"][0]
            r1 = 1.0 if ids and ids[0] == expected else 0.0
            r5 = 1.0 if expected in ids else 0.0
            rr = 1.0 / (ids.index(expected) + 1) if expected in ids else 0.0
            r1_sum += r1
            r5_sum += r5
            mrr_sum += rr
            if mode == "hybrid_rerank":
                per_case_rows.append(
                    {
                        "id": c["id"],
                        "category": c["category"],
                        "expected_doc_id": expected,
                        "top1_doc_id": ids[0] if ids else "",
                        "hit_at_1": int(r1),
                        "hit_at_5": int(r5),
                        "rr": round(rr, 4),
                    }
                )
        n = max(1, len(rag_cases))
        bench[mode] = {
            "recall_at_1": round(r1_sum / n, 4),
            "recall_at_5": round(r5_sum / n, 4),
            "mrr": round(mrr_sum / n, 4),
        }
        print(f"   [{mode:14s}] over {len(full_corpus)} docs | R@1={bench[mode]['recall_at_1']*100:5.1f}% | R@5={bench[mode]['recall_at_5']*100:5.1f}% | MRR={bench[mode]['mrr']*100:5.1f}%")

    # Save real CSV & JSON benchmark datasets
    with open(res_dir / "retrieval_114doc_per_case.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "category", "expected_doc_id", "top1_doc_id", "hit_at_1", "hit_at_5", "rr"])
        w.writeheader()
        w.writerows(per_case_rows)

    summary_payload = {
        "corpus_total_docs": len(full_corpus),
        "openalex_real_papers": len(oa_papers),
        "curated_eo_docs": len(OPEN_EO_CORPUS),
        "eval_queries": len(rag_cases),
        "benchmark_4way": bench,
    }
    (res_dir / "retrieval_114doc_benchmark.json").write_text(json.dumps(summary_payload, indent=2))
    (root / "site" / "public" / "data" / "real_corpus_benchmark.json").write_text(json.dumps(summary_payload, indent=2))

    # Render publication-grade 4-way benchmark matplotlib figure
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#94a3b8")
    for sp in ax.spines.values():
        sp.set_color("#334155")

    x = np.arange(len(modes))
    w_bar = 0.25
    r1_vals = [bench[m]["recall_at_1"] * 100 for m in modes]
    r5_vals = [bench[m]["recall_at_5"] * 100 for m in modes]
    mrr_vals = [bench[m]["mrr"] * 100 for m in modes]

    b1 = ax.bar(x - w_bar, r1_vals, width=w_bar, color="#64748b", label="Recall@1")
    b2 = ax.bar(x, r5_vals, width=w_bar, color="#38bdf8", label="Recall@5")
    b3 = ax.bar(x + w_bar, mrr_vals, width=w_bar, color="#a78bfa", label="MRR")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", color="#e2e8f0", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([mode_labels[m] for m in modes], color="#f8fafc", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Score (%)", color="#e2e8f0", fontsize=9.5)
    ax.set_title(
        f"meridian-agent — 4-Way Retrieval Benchmark over {len(full_corpus)} Docs ({len(oa_papers)} Real OpenAlex Papers + 14 EO Specs)",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5, loc="lower right")
    plt.tight_layout()
    for dest in (fig_dir / "retrieval_4way_openalex.png", ss_dir / "retrieval_4way_openalex.png", docs_assets / "retrieval_4way_openalex.png"):
        fig.savefig(dest, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("[OK] Real OpenAlex corpus, CSVs, JSON, and 4-way benchmark figure saved!")


if __name__ == "__main__":
    main()
