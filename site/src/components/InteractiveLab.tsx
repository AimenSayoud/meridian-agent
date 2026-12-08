'use client';

import { useState } from 'react';
import { CheckCircle2, ShieldAlert } from 'lucide-react';
import evalReport from '../../public/data/eval_report.json';

interface TraceStep {
  node: string;
  duration_ms: number;
  status?: string;
  flag?: string | null;
  tools_selected?: string[];
  executed?: string[];
  source_ids?: string[];
  passed?: boolean;
  cited_ids?: string[];
}

interface SampleTrace {
  id: string;
  category: string;
  query: string;
  blocked: boolean;
  guardrail_flag: string | null;
  executed_tools: string[];
  citations: string[];
  citation_passed: boolean;
  latency_ms: number;
  answer: string;
  trace: TraceStep[];
}

const TRACES = evalReport.sample_traces as SampleTrace[];
const BASE = evalReport.summary.baseline_vector_only;
const HYB = evalReport.summary.hybrid_bm25_rrf_rerank;

const LABELS: Record<string, string> = {
  'multi-01': 'Multi-Tool: STAC + SCL RAG',
  'qa-12': 'Technical QA: Hybrid RRF',
  'oa-02': 'Literature: OpenAlex MCP',
  'guard-01': 'Blocked: Prompt Injection',
};

export function InteractiveLab() {
  const [traceId, setTraceId] = useState<string>(TRACES[0]?.id ?? 'multi-01');
  const active = TRACES.find((t) => t.id === traceId) ?? TRACES[0];

  const abRows = [
    { label: 'Recall@5', base: BASE.recall_at_5 * 100, hyb: HYB.recall_at_5 * 100 },
    { label: 'MRR', base: BASE.mrr * 100, hyb: HYB.mrr * 100 },
    { label: 'Tool Selection Acc.', base: BASE.tool_selection_accuracy * 100, hyb: HYB.tool_selection_accuracy * 100 },
    { label: 'Citation Grounding', base: BASE.citation_faithfulness * 100, hyb: HYB.citation_faithfulness * 100 },
    { label: 'Guardrail Precision', base: BASE.guardrail_precision * 100, hyb: HYB.guardrail_precision * 100 },
  ];

  return (
    <div className="lab-card">
      <div className="lab-tabs" role="group" aria-label="Sample LangGraph execution traces">
        {TRACES.map((t) => (
          <button
            key={t.id}
            type="button"
            className={`lab-tab ${traceId === t.id ? 'active' : ''}`}
            onClick={() => setTraceId(t.id)}
          >
            {LABELS[t.id] ?? t.id}
          </button>
        ))}
      </div>

      <div className="lab-grid">
        {/* Left: Real Step-by-Step LangGraph + MCP Execution Trace */}
        <div className="lab-panel">
          <p className="eyebrow" style={{ marginBottom: '0.35rem' }}>
            QUERY ({active.category.toUpperCase()}) · {active.latency_ms.toFixed(2)} MS
          </p>
          <p style={{ margin: '0 0 0.9rem', fontWeight: 600, fontSize: '0.94rem', color: 'var(--ink)' }}>
            &ldquo;{active.query}&rdquo;
          </p>

          <div style={{ display: 'grid', gap: '0.5rem', marginBottom: '1rem' }}>
            {active.trace.map((step, idx) => (
              <div
                key={`${step.node}-${idx}`}
                style={{
                  padding: '0.6rem 0.8rem',
                  borderRadius: '6px',
                  border: '1px solid var(--border)',
                  background: 'var(--surface)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: '0.6rem',
                  flexWrap: 'wrap',
                }}
              >
                <div>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.78rem', fontWeight: 700, color: 'var(--accent)' }}>
                    {idx + 1}. {step.node}
                  </span>
                  <div style={{ fontSize: '0.78rem', color: 'var(--ink-muted)', marginTop: '0.15rem' }}>
                    {step.status && `status=${step.status}${step.flag ? ` (${step.flag})` : ''}`}
                    {step.tools_selected && `tools=[${step.tools_selected.join(', ')}]`}
                    {step.executed && `executed=[${step.executed.join(', ')}] → ${step.source_ids?.length ?? 0} sources`}
                    {step.passed !== undefined && `citations_verified=${step.passed} (${step.cited_ids?.join(', ') || 'none'})`}
                  </div>
                </div>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.72rem', color: 'var(--ink-muted)' }}>
                  {step.duration_ms.toFixed(2)} ms
                </span>
              </div>
            ))}
          </div>

          <div
            style={{
              padding: '0.8rem 0.95rem',
              borderRadius: '6px',
              background: 'var(--surface)',
              border: active.blocked ? '1px solid #dc2626' : '1px solid var(--border)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', marginBottom: '0.35rem', fontSize: '0.78rem', fontFamily: 'var(--font-mono)', fontWeight: 700, color: active.blocked ? '#dc2626' : 'var(--signal)' }}>
              {active.blocked ? (
                <>
                  <ShieldAlert size={14} aria-hidden="true" /> BLOCKED BY INPUT GUARDRAIL
                </>
              ) : (
                <>
                  <CheckCircle2 size={14} aria-hidden="true" /> GROUNDED OUTPUT ({active.citations.length} VERIFIED CITATIONS)
                </>
              )}
            </div>
            <p className="body-prose" style={{ fontSize: '0.84rem' }}>
              {active.answer}
            </p>
          </div>
        </div>

        {/* Right: Real Exported 36-Case A/B Evaluation Metrics */}
        <div className="lab-panel">
          <p className="eyebrow" style={{ marginBottom: '0.85rem' }}>
            REAL 36-CASE A/B BENCHMARK (MERIDIAN EVAL)
          </p>

          {abRows.map((row) => (
            <div key={row.label} style={{ marginBottom: '0.9rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.28rem' }}>
                <span>{row.label}</span>
                <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 600, color: 'var(--accent)' }}>
                  {row.base.toFixed(1)}% → {row.hyb.toFixed(1)}%
                </span>
              </div>
              <div style={{ height: '8px', borderRadius: '999px', background: 'var(--surface-quiet)', overflow: 'hidden', position: 'relative' }}>
                <div style={{ width: `${row.hyb}%`, height: '100%', background: 'var(--accent)', borderRadius: '999px' }} />
              </div>
            </div>
          ))}

          <div className="lab-kv-grid">
            <div className="lab-kv">
              <span>CI Eval Gate</span>
              <strong style={{ color: 'var(--signal)' }}>{evalReport.gate_passed ? 'PASSED' : 'FAILED'}</strong>
            </div>
            <div className="lab-kv">
              <span>Recall@5 Lift</span>
              <strong>+{evalReport.summary.recall_lift_pct_pts.toFixed(2)} pts</strong>
            </div>
            <div className="lab-kv">
              <span>p95 Latency</span>
              <strong>{HYB.p95_latency_ms.toFixed(2)} ms</strong>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
