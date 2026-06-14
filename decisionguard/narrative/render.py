"""
Render layer -- gate (9): verified / interpretation segregation.

The renderer is where the honesty boundary becomes visible to the reader. It:
  * substitutes claim values into fact segments (deterministic),
  * renders fact segments plainly, each carrying a provenance marker,
  * renders interpretation segments under an explicit "Interpretation" label so
    no reader can mistake an LLM judgement for a verified figure,
  * emits a provenance appendix mapping every cited claim to the plugin + query
    that produced it (the audit trail).

This module assumes the reject-severity gates have already passed.
"""

from __future__ import annotations

from ..claims.ledger import ClaimsLedger
from .gates import PLACEHOLDER_RE, substitute
from .llm import NarrativeDraft


def _cited_ids(draft: NarrativeDraft) -> list[str]:
    seen: list[str] = []
    for seg in draft.segments:
        for cid, _ in PLACEHOLDER_RE.findall(seg.text):
            if cid not in seen:
                seen.append(cid)
        for cid in seg.grounds:
            if cid not in seen:
                seen.append(cid)
    return seen


def render_markdown(question: str, draft: NarrativeDraft, ledger: ClaimsLedger) -> str:
    lines: list[str] = []
    lines.append(f"## {question}")
    lines.append("")

    # Assign a stable footnote number to every cited claim, in order of first
    # appearance. The same claim cited twice reuses its number.
    cited = [cid for cid in _cited_ids(draft) if ledger.get(cid) is not None]
    number = {cid: i + 1 for i, cid in enumerate(cited)}

    verified_lines: list[str] = []
    interp_lines: list[str] = []
    for seg in draft.segments:
        rendered = substitute(seg.text, ledger)
        if seg.type == "fact":
            marks = [number[cid] for cid in seg.grounds if cid in number]
            footnote = f" [{', '.join(str(n) for n in sorted(set(marks)))}]" if marks else ""
            verified_lines.append(f"{rendered}{footnote}")
        else:
            interp_lines.append(rendered)

    lines.append("**Verified findings**")
    lines.append("")
    for vl in verified_lines:
        lines.append(f"- {vl}")
    lines.append("")

    if interp_lines:
        lines.append("**Interpretation** *(LLM-generated, not verified)*")
        lines.append("")
        for il in interp_lines:
            lines.append(f"- {il}")
        lines.append("")

    # Numbered references -- the audit trail. Each footnote maps to the exact
    # claim, the plugin that computed it, and the query that produced it.
    lines.append("**References**")
    lines.append("")
    for cid in cited:
        c = ledger.get(cid)
        lines.append(
            f"{number[cid]}. {c.display('subject')} = {c.display('value')} "
            f"(`{cid}` via plugin `{c.source_plugin}`; {c.source_query})"
        )
    lines.append("")
    return "\n".join(lines)
