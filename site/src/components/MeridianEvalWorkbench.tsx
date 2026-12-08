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
const MODES = Object.entries(realBench.benchmark_4way) as Array<
  [string, { recall_at_1: number; recall_at_5: number; mrr: number }]
>;

const MODE_LABELS: Record<string, string> = {
  vector_only: 'Vector Only (Dense Baseline)',
  bm25_only: 'BM25 Lexical Only',
  hybrid_rrf: 'Hybrid BM25 + Vector (RRF)',
  hybrid_rerank: 'Hybrid RRF + Rerank',
};

export function MeridianEvalWorkbench() {
  const [selectedTraceIdx, setSelectedTraceIdx] = useState<number>(0);
  const [selectedMode, setSelectedMode] = useState<string>('hybrid_rerank');

  const activeTrace = TRACES[selectedTraceIdx] ?? TRACES[0];
  const activeMetrics =
    realBench.benchmark_4way[selectedMode as keyof typeof realBench.benchmark_4way] ??
    realBench.benchmark_4way.hybrid_rerank;

  return (
    <div className="lab-card">
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(330px, 1fr))',
          gap: '1.5rem',
          alignItems: 'start',
        }}
      >
        {/* Left: Real 114-Doc OpenAlex 4-Way Retrieval Benchmark */}
        <div className="lab-panel" style={{ minWidth: 0 }}>
          <div style={{ marginBottom: '0.9rem' }}>
            <strong style={{ fontFamily: 'var(--font-display)', fontSize: '1.02rem' }}>
              114-Document Real OpenAlex Retrieval Ablation
            </strong>
            <p style={{ margin: '0.25rem 0 0', fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
              {realBench.openalex_real_papers} live OpenAlex papers + {realBench.curated_eo_docs} EO/HPC notes ·{' '}
              {realBench.eval_queries} domain queries. Click a retriever mode to inspect.
            </p>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
            {MODES.map(([key, stats]) => {
              const isSelected = key === selectedMode;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setSelectedMode(key)}
                  style={{
                    textAlign: 'left',
                    padding: '0.75rem 0.9rem',
                    borderRadius: '8px',
                    border: `1px solid ${isSelected ? 'var(--accent)' : 'var(--border)'}`,
                    background: isSelected ? 'var(--accent-soft)' : 'var(--surface)',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'baseline',
                      gap: '0.5rem',
                      marginBottom: '0.45rem',
                    }}
                  >
                    <span style={{ fontWeight: 600, fontSize: '0.86rem' }}>
                      {MODE_LABELS[key] ?? key}
                    </span>
                    <span
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.78rem',
                        fontVariantNumeric: 'tabular-nums',
                        color: 'var(--accent)',
                        fontWeight: 700,
                      }}
                    >
                      R@1 {(stats.recall_at_1 * 100).toFixed(1)}% · MRR {(stats.mrr * 100).toFixed(1)}%
                    </span>
                  </div>

                  {/* Clean horizontal metric bar */}
                  <div
                    style={{
                      height: '7px',
                      borderRadius: '999px',
                      background: 'var(--surface-quiet)',
                      overflow: 'hidden',
                    }}
                  >
                    <div
                      style={{
                        width: `${Math.round(stats.mrr * 100)}%`,
                        height: '100%',
                        background: key === 'vector_only' ? 'var(--signal)' : 'var(--accent)',
                        borderRadius: '999px',
                      }}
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
        <div className="lab-panel" style={{ minWidth: 0 }}>
          <div style={{ marginBottom: '0.85rem' }}>
            <strong style={{ fontFamily: 'var(--font-display)', fontSize: '1.02rem' }}>
              LangGraph &amp; MCP Execution Trace
            </strong>
            <p style={{ margin: '0.25rem 0 0', fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
              Real traces exported by <code>meridian eval</code> showing tool routing, citations, and guardrail enforcement.
            </p>
          </div>

          <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap', marginBottom: '0.9rem' }}>
            {TRACES.map((tr, idx) => (
              <button
                key={tr.id}
                type="button"
                className={`lab-tab ${idx === selectedTraceIdx ? 'active' : ''}`}
                onClick={() => setSelectedTraceIdx(idx)}
              >
                {tr.id} · {tr.category}
              </button>
            ))}
          </div>

          {activeTrace && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
              <div
                style={{
                  padding: '0.7rem 0.85rem',
                  borderRadius: '8px',
                  background: 'var(--surface)',
                  border: '1px solid var(--border)',
                  fontSize: '0.85rem',
                }}
              >
                <span style={{ fontSize: '0.74rem', color: 'var(--ink-muted)', display: 'block' }}>
                  User Query
                </span>
                <strong>{activeTrace.query}</strong>
              </div>

              {/* Execution Stepper */}
              <ol
                style={{
                  listStyle: 'none',
                  margin: 0,
                  padding: 0,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '0.4rem',
                }}
              >
                {activeTrace.trace.map((step, i) => (
                  <li
                    key={`${step.node}-${i}`}
                    style={{
                      display: 'grid',
                      gridTemplateColumns: '124px 1fr',
                      gap: '0.6rem',
                      padding: '0.5rem 0.7rem',
                      borderRadius: '6px',
                      background: 'var(--surface)',
                      border: '1px solid var(--border)',
                      fontSize: '0.8rem',
                    }}
                  >
                    <code style={{ color: 'var(--accent)', fontWeight: 600 }}>{step.node}</code>
                    <span style={{ color: 'var(--ink-muted)', minWidth: 0 }}>{formatStepSummary(step)}</span>
                  </li>
                ))}
              </ol>

              {/* Grounded Output / Citations */}
              <div
                style={{
                  padding: '0.75rem 0.85rem',
                  borderRadius: '8px',
                  background: activeTrace.blocked ? 'rgba(194, 65, 12, 0.08)' : 'var(--surface)',
                  border: `1px solid ${activeTrace.blocked ? 'var(--signal)' : 'var(--border)'}`,
                  fontSize: '0.84rem',
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    gap: '0.5rem',
                    marginBottom: '0.35rem',
                    fontSize: '0.75rem',
                  }}
                >
                  <span style={{ fontWeight: 700, color: activeTrace.blocked ? 'var(--signal)' : 'var(--accent)' }}>
                    {activeTrace.blocked ? `BLOCKED (${activeTrace.guardrail_flag})` : 'VERIFIED GROUNDED RESPONSE'}
                  </span>
                  {activeTrace.citations && activeTrace.citations.length > 0 && (
                    <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--ink-muted)' }}>
                      {activeTrace.citations.map((c) => `[${c}]`).join(' ')}
                    </span>
                  )}
                </div>
                <p style={{ margin: 0, color: 'var(--ink-muted)', lineHeight: 1.55 }}>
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
