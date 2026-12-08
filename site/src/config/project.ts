import type { ProjectConfig } from '@/types/project';

export const PROJECT: ProjectConfig = {
  slug: 'meridian-agent',
  name: 'meridian-agent',
  badgeText: 'Agentic AI + Evals · CI Verified',
  domainKicker: 'Agentic AI & Retrieval Evals · LangGraph, MCP & Hybrid RAG',
  heroMedia: {
    src: '/screenshots/retrieval_4way_openalex.png',
    alt: '4-Way Retrieval Benchmark across 114 peer-reviewed OpenAlex papers and EO/HPC notes',
    caption: '4-way retrieval ablation over 100 live OpenAlex papers + 14 EO/HPC notes',
    meta: 'R@1: 90% → 100%',
  },
  datasets: [
    {
      name: 'OpenAlex Scientific Paper Corpus',
      format: 'JSONL',
      summary: '100 peer-reviewed open-access papers with reconstructed abstracts & DOIs fetched live from OpenAlex API.',
      repoPath: 'data/openalex_corpus.jsonl',
    },
    {
      name: '4-Way Retrieval Per-Case Results',
      format: 'CSV',
      summary: 'Query-level Recall@1, Recall@5, and reciprocal rank across vector_only, bm25_only, hybrid_rrf, and hybrid_rerank.',
      repoPath: 'results/retrieval_114doc_per_case.csv',
    },
    {
      name: '36-Case Golden Agent Eval Suite',
      format: 'JSONL',
      summary: 'Curated benchmark covering EO/HPC technical QA, multi-tool STAC+RAG queries, OpenAlex lookups, and prompt-injection attacks.',
      repoPath: 'evals/golden.jsonl',
    },
  ],
  headline: 'Stateful LangGraph & MCP scientific research agent gated by a 36-case eval harness.',
  summary:
    'Production-style scientific & geospatial agent pairing a compiled LangGraph StateGraph and standalone MCP tool server (STAC, OpenAlex, Hybrid RAG) with deterministic citation grounding, prompt-injection guardrails, FastAPI SSE streaming, SQLite MLflow tracking, and automated CI regression gates.',
  problemStatement:
    'Most LLM prototypes wrap a single prompt with unmeasured vector search—missing exact technical identifiers (SCL class 9, SNAPHU, EPSG:32634, EGM2008), fabricating citations, and shipping silent regressions whenever prompts or retrievers change.',
  solutionOverview:
    'Implements an explicit LangGraph state machine (`input_guard → router → mcp_tools → synthesize → verify_citations`) calling a decoupled MCP server (`knowledge_retrieve`, `stac_search`, `openalex_search`), evaluated continuously across 36 curated golden cases with A/B retrieval benchmarks logged to MLflow.',
  repoUrl: 'https://github.com/AimenSayoud/meridian-agent',
  ciBadgeUrl: 'https://github.com/AimenSayoud/meridian-agent/actions/workflows/ci.yml/badge.svg',
  ciRunUrl: 'https://github.com/AimenSayoud/meridian-agent/actions',
  licenseLabel: 'MIT License',
  hasCitation: true,
  theme: {
    accentLight: '#6d28d9',
    accentDark: '#a78bfa',
    accentSoftLight: '#ede9fe',
    accentSoftDark: '#26174a',
    accentInkLight: '#ffffff',
    accentInkDark: '#140b29',
    signalLight: '#047857',
    signalDark: '#34d399',
  },
  metrics: [
    { label: 'Real Corpus', value: '114 Papers', note: '100 live OpenAlex + 14 EO/HPC notes' },
    { label: 'R@1 / MRR Lift', value: '90% → 100%', note: 'Vector-Only vs Hybrid RRF+Rerank' },
    { label: 'Eval Suite', value: '36 Golden Cases', note: 'QA · STAC · OpenAlex · Attacks' },
    { label: 'Guardrail Precision', value: '100% Blocked', note: 'Citations verified · injections blocked' },
  ],
  pipelineCaption:
    'Compiled LangGraph StateGraph orchestrating guarded routing, decoupled MCP tools, grounded synthesis, and deterministic citation verification.',
  pipelineStages: [
    { step: '01', title: 'Input Guard', subtitle: 'Guardrails', detail: 'Injection & scope filter' },
    { step: '02', title: 'LangGraph', subtitle: 'Tool Router', detail: 'Bounded step budget' },
    { step: '03', title: 'MCP Server', subtitle: '3 Typed Tools', detail: 'Hybrid RAG · STAC · OpenAlex', accent: true },
    { step: '04', title: 'Citation Gate', subtitle: 'Verify + SSE', detail: '100% grounded sources' },
  ],
  modules: [
    { path: 'meridian/graph.py', role: 'Compiled LangGraph StateGraph with bounded max_steps, conditional guard edges & trace events', stack: 'LangGraph · Python' },
    { path: 'mcp_server/server.py', role: 'Standalone FastMCP server exposing typed `knowledge_retrieve`, `stac_search`, and `openalex_search`', stack: 'MCP SDK · Pydantic v2' },
    { path: 'meridian/retrieval.py', role: 'Hybrid BM25 + cosine vector + Reciprocal Rank Fusion + reranker + PostgreSQL pgvector DDL', stack: 'NumPy · pgvector · HF' },
    { path: 'meridian/guardrails.py', role: 'Prompt-injection blocker, out-of-scope refusal, and strict `[source_id]` citation verification', stack: 'Python · Regex' },
    { path: 'evals/', role: '36-case `golden.jsonl`, 5-dimension `metrics.py`, A/B `run_eval.py`, SQLite MLflow logger & CI gate', stack: 'MLflow · pytest' },
    { path: 'api/main.py', role: 'FastAPI backend exposing JSON `/api/chat`, Server-Sent Events `/api/chat/stream` & `/api/evals/latest`', stack: 'FastAPI · SSE' },
  ],
  decisions: [
    {
      title: 'Explicit LangGraph StateGraph over opaque loops',
      rationale:
        'Modeling `input_guard → router → mcp_tools → synthesize → verify_citations` as typed nodes with bounded `max_steps` makes every tool decision inspectable in traces and testable deterministically in CI.',
    },
    {
      title: 'Decoupled MCP tool server',
      rationale:
        'Wrapping `knowledge_retrieve`, `stac_search`, and `openalex_search` behind the Model Context Protocol keeps tool contracts reusable across LangGraph, FastAPI, and desktop MCP clients.',
    },
    {
      title: 'Namespace-scoped citation verification',
      rationale:
        'Deterministic verification caught a real edge case where prose examples like `[doc_id]` collided with generic bracket regexes; scoping citations to structured source namespaces (`[s2-scl-06]`, `[stac-...]`, `[oa-...]`) enforces strict grounding without false positives.',
    },
    {
      title: 'Intel-Mac & CI-friendly MLOps + optional Colab GPU runner',
      rationale:
        'SQLite-backed MLflow (`sqlite:///mlflow.db`) and an `Embedder` protocol keep CI fast (<4s) while `scripts/colab_hf_eval.py` runs full Hugging Face `sentence-transformers` benchmarks on Google Colab T4 GPUs.',
    },
  ],
  stack: ['Python 3.11 / 3.12', 'LangGraph', 'MCP (FastMCP)', 'Hybrid RAG (BM25 + RRF)', 'PostgreSQL / pgvector', 'FastAPI SSE', 'Pydantic v2', 'MLflow', 'Hugging Face', 'Docker Compose', 'pytest', 'Ruff'],
  quickstartCommands: [
    'git clone https://github.com/AimenSayoud/meridian-agent.git && cd meridian-agent',
    'python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"',
    'meridian eval && pytest -v',
    'uvicorn api.main:app --reload   # SSE stream at POST /api/chat/stream',
  ],
  screenshots: [
    {
      src: '/screenshots/retrieval_4way_openalex.png',
      title: '4-Way Retrieval Benchmark on 114-Doc Real OpenAlex Corpus',
      caption: 'Real matplotlib benchmark over 100 peer-reviewed OpenAlex papers + 14 EO/HPC notes: Hybrid BM25 + Vector + RRF + Reranking lifts Recall@1 from 90.0% to 100.0% and MRR from 93.5% to 100.0%. Raw CSV in `results/retrieval_114doc_per_case.csv`.',
    },
    {
      src: '/screenshots/meridian-ab-eval.svg',
      title: '36-Case Automated A/B Agent Eval Benchmark',
      caption: 'Generated directly by `meridian eval`: compares Vector-Only baseline against Hybrid BM25 + Vector + RRF + Reranking across Recall@5, MRR, Tool Accuracy, Citation Grounding, and Guardrail Precision.',
    },
  ],
  labTitle: 'Interactive LangGraph Trace & A/B Eval Inspector',
  labSubtitle: 'Step through real exported agent traces (multi-tool STAC + RAG, OpenAlex literature, and blocked prompt injection) and compare retrieval modes.',
};
