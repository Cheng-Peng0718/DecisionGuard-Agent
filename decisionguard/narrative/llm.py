"""
Narrative generation interface.

The narrative LLM does NOT write final prose. It emits a structured draft: a list
of segments, each tagged `fact` or `interpretation`, where every figure is a
placeholder of the form [[claim:ID:field]] and never a literal number. The gates
then operate on this structured draft.

The LLM is injected as a callable so the pipeline is testable and runs offline.
`generate_draft(question, ledger, generate_fn)` -> NarrativeDraft.

To use a real frontier model, pass a generate_fn that:
  1. builds a prompt from the question + a serialised view of the ledger,
  2. instructs the model to return ONLY the segment JSON described below,
  3. parses and returns it.
The mock below returns a fixed draft for the weekly-clinic scenario, and
intentionally contains one unsupported causal sentence so that the causal gate
has something to catch in the demo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

from ..claims.ledger import ClaimsLedger

SegmentType = Literal["fact", "interpretation"]


@dataclass
class Segment:
    type: SegmentType
    text: str                       # may contain [[claim:ID:field]] placeholders
    grounds: list[str] = field(default_factory=list)  # claim_ids this segment rests on


@dataclass
class NarrativeDraft:
    segments: list[Segment]


# A generate_fn takes the question and a ledger and returns a NarrativeDraft.
GenerateFn = Callable[[str, ClaimsLedger], NarrativeDraft]


def generate_draft(question: str, ledger: ClaimsLedger, generate_fn: GenerateFn) -> NarrativeDraft:
    return generate_fn(question, ledger)


# --------------------------------------------------------------------------
# Mock generator for the weekly-clinic demo.
# --------------------------------------------------------------------------

def mock_weekly_clinic(question: str, ledger: ClaimsLedger) -> NarrativeDraft:
    """Deterministic stand-in for a frontier-model call.

    Note the THIRD segment: it asserts a causal link ('because') between the
    readmission rise (C3) and the satisfaction drop (C4). Neither claim has
    supports_causal=True, so the causal gate must flag this. This is intentional
    -- it demonstrates the gate doing real work rather than rubber-stamping.
    """
    return NarrativeDraft(segments=[
        Segment(
            type="fact",
            text=("[[claim:C1:entity]] reached [[claim:C1:value]] in week "
                  "[[claim:C1:period]], up from the prior four-week baseline, "
                  "against a network average of [[claim:C2:value]]."),
            grounds=["C1", "C2"],
        ),
        Segment(
            type="fact",
            text=("The gap between [[claim:C3:entity]] is [[claim:C3:value]] and "
                  "is statistically distinguishable from chance at the "
                  "conventional level."),
            grounds=["C3"],
        ),
        # ---- intentional causal overreach (should be flagged by gate 5) ----
        Segment(
            type="fact",
            text=("Readmissions climbed because patient satisfaction fell to "
                  "[[claim:C4:value]] over the same window."),
            grounds=["C3", "C4"],
        ),
        Segment(
            type="interpretation",
            text=("One plausible reading is that staffing pressure on the floor "
                  "is affecting both discharge quality and the survey scores, but "
                  "this would need a dedicated analysis to confirm."),
            grounds=[],
        ),
    ])
