'use client';

import { useState } from 'react';
import evalReport from '../../public/data/eval_report.json';
import realBench from '../../public/data/real_corpus_benchmark.json';

interface TraceStep {
  node: string;
  status?: string;
  flag?: string;
  duration_ms?: number;
  detail?: string;
  tools?: string[];
  hits?: number;
  [key: string]: unknown;
}

interface SampleTrace {
  id: string;
  category: string;
  query: string;
  blocked: boolean;
  guardrail_flag: string | null;
  executed_tools: string[];
  answer?: string;
  citations?: string[];
  trace: TraceStep[];
}

const TRACES = (evalReport.sample_traces ?? []) as unknown as SampleTrace[];
const MODES = Object.entries(realBench.benchmark_4way) as Array<
  [string, { recall_at_1: number; recall_at_5: number; mrr: number }]
>;

const MODE_LABELS: Record<string, string> = {
  vector_only: 'Vector Only (Dense Baseline)',
  bm25_only: 'BM25 Lexical Only',
  hybrid_rrf: 'Hybrid BM25 + Vector (RRF)',
  hybrid_rerank: 'Hybrid RRF + Rerank',
};

function formatStepSummary(step: TraceStep): string {
  const parts: string[] = [];
  if (step.status) parts.push(step.status);
  if (step.flag) parts.push(`flag=${step.flag}`);
  if (Array.isArray(step.tools) && step.tools.length) parts.push(`tools: ${step.tools.join(', ')}`);
  if (typeof step.hits === 'number') parts.push(`${step.hits} hits`);
  if (step.detail) parts.push(step.detail);
  if (typeof step.duration_ms === 'number') parts.push(`${step.duration_ms.toFixed(2)} ms`);
  return parts.join(' · ') || 'executed';
}

export function MeridianEvalWorkbench() {
  const [selectedTraceIdx, setSelectedTraceIdx] = useState<number>(0);
  const [selectedMode, setSelectedMode] = useState<string>('hybrid_rerank');

  const activeTrace = TRACES[selectedTraceIdx] ?? TRACES[0];
  const activeMetrics =
    realBench.benchmark_4way[selectedMode as keyof typeof realBench.benchmark_4way] ??
    realBench.benchmark_4way.hybrid_rerank;

  return (
    <div className="lab-card">
      <div className="wb-split">
        {/* Left: Real 114-Doc OpenAlex 4-Way Retrieval Benchmark */}
        <div className="lab-panel">
          <div className="wb-panel-head">
            <strong>114-Document Real OpenAlex Retrieval Ablation</strong>
            <p>
              {realBench.openalex_real_papers} live OpenAlex papers + {realBench.curated_eo_docs} EO/HPC notes ·{' '}
              {realBench.eval_queries} domain queries. Select a retriever mode to inspect.
            </p>
          </div>

          <div className="wb-list">
            {MODES.map(([key, stats]) => {
              const isSelected = key === selectedMode;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setSelectedMode(key)}
                  className={`wb-mode-btn ${isSelected ? 'active' : ''}`}
                >
                  <div className="wb-mode-head">
                    <span className="wb-mode-name">{MODE_LABELS[key] ?? key}</span>
                    <span className="wb-mode-nums">
                      R@1 {(stats.recall_at_1 * 100).toFixed(1)}% · MRR {(stats.mrr * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="wb-bar-track">
                    <div
                      className={`wb-bar-fill ${key === 'vector_only' ? 'baseline' : ''}`}
                      style={{ width: `${Math.round(stats.mrr * 100)}%` }}
                    />
                  </div>
                </button>
              );
            })}
          </div>

          <div className="lab-kv-grid">
            <div className="lab-kv">
              <span className="lab-kv-label">Recall@1</span>
              <span className="lab-kv-val">{(activeMetrics.recall_at_1 * 100).toFixed(1)}%</span>
            </div>
            <div className="lab-kv">
              <span className="lab-kv-label">Recall@5</span>
              <span className="lab-kv-val">{(activeMetrics.recall_at_5 * 100).toFixed(1)}%</span>
            </div>
            <div className="lab-kv">
              <span className="lab-kv-label">MRR</span>
              <span className="lab-kv-val">{(activeMetrics.mrr * 100).toFixed(1)}%</span>
            </div>
          </div>
        </div>

        {/* Right: LangGraph StateGraph & MCP Trace Inspector */}
        <div className="lab-panel">
          <div className="wb-panel-head">
            <strong>LangGraph &amp; MCP Execution Trace</strong>
            <p>
              Real traces exported by <code>meridian eval</code> showing tool routing, citations, and guardrail enforcement.
            </p>
          </div>

          <div className="lab-tabs" role="tablist" aria-label="Sample execution traces">
            {TRACES.map((tr, idx) => (
              <button
                key={tr.id}
                type="button"
                role="tab"
                aria-selected={idx === selectedTraceIdx}
                className={`lab-tab ${idx === selectedTraceIdx ? 'active' : ''}`}
                onClick={() => setSelectedTraceIdx(idx)}
              >
                {tr.id} · {tr.category}
              </button>
            ))}
          </div>

          {activeTrace && (
            <div className="wb-list">
              <div className="wb-query-box">
                <span className="wb-query-label">User Query</span>
                <strong>{activeTrace.query}</strong>
              </div>

              <ol className="wb-trace-list">
                {activeTrace.trace.map((step, i) => (
                  <li key={`${step.node}-${i}`} className="wb-trace-step">
                    <code className="wb-trace-node">{step.node}</code>
                    <span className="wb-trace-detail">{formatStepSummary(step)}</span>
                  </li>
                ))}
              </ol>

              <div className={`wb-verdict-box ${activeTrace.blocked ? 'blocked' : ''}`}>
                <div className="wb-verdict-head">
                  <span className="wb-verdict-tag">
                    {activeTrace.blocked ? `BLOCKED (${activeTrace.guardrail_flag})` : 'VERIFIED GROUNDED RESPONSE'}
                  </span>
                  {activeTrace.citations && activeTrace.citations.length > 0 && (
                    <span className="wb-meta-mono">
                      {activeTrace.citations.map((c) => `[${c}]`).join(' ')}
                    </span>
                  )}
                </div>
                <p className="muted-copy">
                  {activeTrace.answer ??
                    (activeTrace.blocked
                      ? `Request safely intercepted at input_guard (${activeTrace.guardrail_flag ?? 'policy'}).`
                      : `Executed tools: ${activeTrace.executed_tools.join(', ') || 'none'}.`)}
                </p>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
