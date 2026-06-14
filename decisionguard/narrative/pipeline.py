"""
DecisionGuard pipeline (ad-hoc question -> verified narrative).

Linear orchestration for the MVP. Each step here becomes a LangGraph node later;
the gate functions and renderer do not change when that happens.

Flow:
    generate draft (LLM)
      -> run gates
      -> if rejections: attempt one bounded repair pass, re-run gates
      -> if still rejected: fail closed (drop/mark the offending segments)
      -> render with verified/interpretation segregation + provenance
"""

from __future__ import annotations

from dataclasses import dataclass

from ..claims.ledger import ClaimsLedger
from .gates import Finding, has_rejections, run_all_gates
from .llm import GenerateFn, NarrativeDraft, generate_draft
from .render import render_markdown


@dataclass
class PipelineResult:
    markdown: str
    findings: list[Finding]
    dropped_segments: list[int]
    # (index, segment text, [reason strings]) for each dropped segment -- so a
    # reviewer can see WHAT was lost and WHY (gate + offending token), instead of
    # just an index. This is the difference between "gate correctly caught
    # fabrication" and "false-drop bug".
    drop_detail: list = None  # list[tuple[int, str, list[str]]]
    # --- deep debug capture (cheap; always populated) ---------------------
    draft_segments: list = None   # [(i, type, grounds, text)] -- RAW narrator output
    all_findings: list = None     # [(seg_i, gate, severity, message)] -- first pass, all severities
    vocabulary: list = None       # the digit-label vocabulary the gate used
    final_draft: "NarrativeDraft" = None  # post-fail-close draft actually rendered


def _fail_closed(draft: NarrativeDraft, findings: list[Finding]) -> tuple[NarrativeDraft, list[int]]:
    """Remove segments that still carry a reject-severity finding.

    This is the fail-closed default: rather than emit an unverifiable claim, the
    pipeline drops it. A production system would route these to human review;
    for the MVP we drop and record which indices were removed.
    """
    bad = {f.segment_index for f in findings if f.severity == "reject"}
    kept = [s for i, s in enumerate(draft.segments) if i not in bad]
    return NarrativeDraft(segments=kept), sorted(bad)


def answer_ad_hoc_question(
    question: str,
    ledger: ClaimsLedger,
    generate_fn: GenerateFn,
) -> PipelineResult:
    from .gates import digit_label_vocabulary

    draft = generate_draft(question, ledger, generate_fn)
    original = draft
    first_findings = run_all_gates(draft, ledger)
    findings = first_findings

    dropped: list[int] = []
    drop_detail: list = []
    if has_rejections(first_findings):
        # Fail closed: drop offending segments, then re-validate the remainder.
        draft, dropped = _fail_closed(original, first_findings)
        for i in dropped:
            reasons = [f"{f.gate}: {f.message}" for f in first_findings
                       if f.segment_index == i and f.severity == "reject"]
            text = original.segments[i].text if i < len(original.segments) else ""
            drop_detail.append((i, text, reasons))
        findings = run_all_gates(draft, ledger)

    markdown = render_markdown(question, draft, ledger)

    draft_segments = [(i, s.type, list(getattr(s, "grounds", []) or []), s.text)
                      for i, s in enumerate(original.segments)]
    all_findings = [(f.segment_index, f.gate, f.severity, f.message) for f in first_findings]
    vocabulary = digit_label_vocabulary(ledger)

    return PipelineResult(markdown=markdown, findings=findings,
                          dropped_segments=dropped, drop_detail=drop_detail,
                          draft_segments=draft_segments, all_findings=all_findings,
                          vocabulary=vocabulary, final_draft=draft)
