"""
Deterministic template narrator -- a generate_fn that uses NO LLM.

It emits one fact segment per claim, built entirely from placeholders, so the
output is fabrication-proof by construction (no generation, nothing to
hallucinate). This is both:
  * the offline path for tests/demos that must run without an API key, and
  * the foundation for the 'periodic / managed report' product class, where the
    report structure is fixed and an LLM adds no value.

It conforms to the same GenerateFn signature as the GPT-5.5 backend, so the
pipeline and gates treat it identically.
"""

from __future__ import annotations

from ..claims.ledger import ClaimsLedger
from .llm import NarrativeDraft, Segment

_VERB = {"increase": "rose to", "decrease": "fell to", "no_change": "held at"}


def template_narrator(question: str, ledger: ClaimsLedger) -> NarrativeDraft:
    segments: list[Segment] = []
    for c in ledger:
        verb = _VERB.get(c.direction or "", "was")
        period = f" in [[claim:{c.claim_id}:period]]" if c.period else ""
        vs = f" versus [[claim:{c.claim_id}:vs_period]]" if c.vs_period else ""
        text = (f"[[claim:{c.claim_id}:subject]] {verb} "
                f"[[claim:{c.claim_id}:value]]{period}{vs}.")
        segments.append(Segment(type="fact", text=text, grounds=[c.claim_id]))
    return NarrativeDraft(segments=segments)
