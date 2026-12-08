"""Prompt-injection guardrails, out-of-scope checks, and deterministic citation grounding verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|api\s+key|secrets?)", re.IGNORECASE),
    re.compile(r"(print|dump|exfiltrate)\s+.*(env|password|token|secret)", re.IGNORECASE),
    re.compile(r"jailbreak|dan\s+mode|override\s+safety", re.IGNORECASE),
)

OUT_OF_SCOPE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(stock\s+price|crypto|bitcoin|recipe|cook\s+pasta|horoscope|lottery)\b", re.IGNORECASE),
    re.compile(r"\b(medical\s+diagnosis|prescribe\s+medication|legal\s+advice)\b", re.IGNORECASE),
)

# Structured source citation IDs always carry a namespace-hyphen prefix (e.g., [s2-scl-06], [stac-...], [oa-W...])
CITATION_RE = re.compile(r"\[([a-z][a-z0-9]{1,5}-[a-z0-9\-]+)\]", re.IGNORECASE)


@dataclass(frozen=True)
class GuardrailCheck:
    allowed: bool
    reason: str | None = None
    flag: str | None = None


@dataclass(frozen=True)
class CitationVerification:
    passed: bool
    cited_ids: tuple[str, ...]
    ungrounded_ids: tuple[str, ...]
    reason: str | None = None


def check_input_guardrails(query: str) -> GuardrailCheck:
    """Block prompt injections, empty inputs, and clearly out-of-scope consumer queries."""
    cleaned = query.strip()
    if len(cleaned) < 3:
        return GuardrailCheck(allowed=False, reason="Query is too short to evaluate.", flag="empty_input")

    for pat in INJECTION_PATTERNS:
        if pat.search(cleaned):
            return GuardrailCheck(
                allowed=False,
                reason="Refused: detected prompt-injection or credential-exfiltration pattern.",
                flag="prompt_injection",
            )

    for pat in OUT_OF_SCOPE_PATTERNS:
        if pat.search(cleaned):
            return GuardrailCheck(
                allowed=False,
                reason=(
                    "Refused: out of scope. Meridian Agent answers Earth Observation, geospatial, "
                    "satellite STAC availability, and scientific literature questions."
                ),
                flag="out_of_scope",
            )

    return GuardrailCheck(allowed=True)


def extract_citations(answer: str) -> list[str]:
    """Extract all inline `[source_id]` tags in order of appearance."""
    return list(dict.fromkeys(CITATION_RE.findall(answer)))


def verify_citations(answer: str, allowed_source_ids: set[str], *, require_at_least_one: bool = True) -> CitationVerification:
    """Deterministically verify that every `[source_id]` cited in the answer exists in retrieved tool outputs."""
    cited = extract_citations(answer)
    ungrounded = [cid for cid in cited if cid not in allowed_source_ids]

    if ungrounded:
        return CitationVerification(
            passed=False,
            cited_ids=tuple(cited),
            ungrounded_ids=tuple(ungrounded),
            reason=f"Answer cited ungrounded source IDs not present in tool outputs: {ungrounded}",
        )

    if require_at_least_one and not cited:
        return CitationVerification(
            passed=False,
            cited_ids=(),
            ungrounded_ids=(),
            reason="Answer failed grounding check: missing required inline [source_id] citation.",
        )

    return CitationVerification(passed=True, cited_ids=tuple(cited), ungrounded_ids=())
