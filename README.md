# meridian-agent

[![CI](https://github.com/AimenSayoud/meridian-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/AimenSayoud/meridian-agent/actions/workflows/ci.yml)
[![Interactive Showcase](https://img.shields.io/badge/Live-Interactive%20Showcase-7c3aed.svg)](https://aimensayoud.github.io/meridian-agent/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Live Interactive Eval & Trace Showcase:** [aimensayoud.github.io/meridian-agent](https://aimensayoud.github.io/meridian-agent/) — inspect the A/B retrieval benchmark (Vector-Only vs Hybrid BM25+RRF+Rerank) and step through real LangGraph + MCP execution traces directly in your browser.

Stateful **LangGraph** & **Model Context Protocol (MCP)** scientific/geospatial research agent built with **Hybrid RAG** (`BM25 + pgvector + Reciprocal Rank Fusion + Reranking`), **citation grounding & prompt-injection guardrails**, **FastAPI SSE streaming**, **SQLite-backed MLflow tracking**, and an automated **36-case CI eval regression gate**.

![Meridian Agent 4-Way Retrieval Benchmark on 114-Document OpenAlex Corpus](results/figures/retrieval_4way_openalex.png)

## Real Dataset & Benchmark Results (`data/` & `results/`)

To evaluate retrieval beyond toy fixtures, [`scripts/fetch_real_openalex_corpus.py`](scripts/fetch_real_openalex_corpus.py) fetches **100 real peer-reviewed open-access papers** (with reconstructed abstracts & DOIs) from the live **OpenAlex API** (Sentinel-2, SAR interferometry, wetlands, HPC, LangGraph/RAG) and benchmarks 4 retrieval modes over the combined **114-document corpus**:

| Retrieval Mode | Recall@1 | Recall@5 | MRR | Source Data |
|---|---:|---:|---:|---|
| `vector_only` (dense cosine baseline) | 90.0% | 100.0% | 93.5% | [`retrieval_114doc_per_case.csv`](results/retrieval_114doc_per_case.csv) |
| `bm25_only` (lexical BM25) | 100.0% | 100.0% | 100.0% | [`retrieval_114doc_per_case.csv`](results/retrieval_114doc_per_case.csv) |
| `hybrid_rrf` (BM25 + Vector + RRF) | 100.0% | 100.0% | 100.0% | [`retrieval_114doc_per_case.csv`](results/retrieval_114doc_per_case.csv) |
| `hybrid_rerank` (BM25 + Vector + RRF + Rerank) | **100.0%** | **100.0%** | **100.0%** | [`retrieval_114doc_benchmark.json`](results/retrieval_114doc_benchmark.json) |

- **Real OpenAlex Corpus (100 papers, JSONL):** [`data/openalex_corpus.jsonl`](data/openalex_corpus.jsonl)
- **Per-Case Benchmark CSV:** [`results/retrieval_114doc_per_case.csv`](results/retrieval_114doc_per_case.csv)
- **36-Case End-to-End Agent Eval Report:** ![Meridian Agent A/B Eval Benchmark](docs/assets/meridian-ab-eval.svg)

## Architecture

```mermaid
flowchart LR
    Client["Client / Next.js Showcase"] --> API["FastAPI SSE Backend\n(/api/chat/stream, Pydantic v2)"]
    API --> Guard["Input Guardrail\n(Prompt Injection & Scope)"]
    Guard --> Graph["LangGraph StateGraph\n(Router -> MCP Tools ->\nSynthesize -> Verify Citations)"]
    Graph --> MCP["Standalone MCP Server\n(knowledge_retrieve, stac_search,\nopenalex_search)"]
    MCP --> RAG["Hybrid Retriever\n(BM25 + pgvector + RRF + Rerank)"]
    MCP --> Ext["Public APIs\n(Planetary Computer STAC,\nOpenAlex)"]
    Eval["36-Case Golden Eval Harness\n(CI Regression Gate)"] --> Graph
    Eval --> MLF["MLflow Tracking\n(SQLite mlflow.db)"]
```

## Repository Layout

| Path | Responsibility |
|---|---|
| `meridian/graph.py` | Compiled `LangGraph` `StateGraph` (`input_guard → router → execute_tools → synthesize → verify_citations`) with bounded step count & trace logging |
| `meridian/retrieval.py` | Hybrid BM25 + dense cosine vector + Reciprocal Rank Fusion (`1/(k+rank)`) + reranker + PostgreSQL `pgvector`/`tsvector` DDL |
| `meridian/guardrails.py` | Prompt-injection detector, out-of-scope refusal, and deterministic `[source_id]` inline citation grounding verifier |
| `mcp_server/server.py` | Standalone Python MCP server (`FastMCP`) exposing typed `knowledge_retrieve`, `stac_search`, and `openalex_search` tools |
| `evals/` | 36-case curated `golden.jsonl`, 5-dimension `metrics.py`, and A/B `run_eval.py` (logs to SQLite MLflow & gates CI) |
| `api/` | FastAPI service with `/health`, `/api/chat`, `/api/chat/stream` (SSE trace + answer events), and `/api/evals/latest` |
| `scripts/colab_hf_eval.py` | Optional Google Colab T4 GPU runner for Hugging Face `sentence-transformers` benchmarks saved to Drive |
| `site/` | Standalone Next.js 15 Interactive Eval & Trace Inspector deployed to GitHub Pages |
| `tests/` | Hermetic `pytest` suite covering retrieval lift, guardrails, MCP tools, LangGraph state transitions, and FastAPI SSE |

## Quick Start

```bash
git clone https://github.com/AimenSayoud/meridian-agent.git
cd meridian-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run the 36-case A/B evaluation suite & CI regression gate
meridian eval

# Run linter & test suite
ruff check .
pytest -v

# Start FastAPI SSE server (OpenAPI docs at http://127.0.0.1:8000/docs)
uvicorn api.main:app --reload
```

Or run with **PostgreSQL + pgvector** via lean 2-container Docker Compose:

```bash
docker compose up --build
```

Optional: enable SQLite MLflow + real Hugging Face embeddings (locally or on Google Colab T4 GPU):

```bash
pip install -e ".[mlops]"
python scripts/colab_hf_eval.py --model BAAI/bge-small-en-v1.5
```

## License

MIT — see [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
