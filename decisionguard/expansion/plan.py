"""
Question expansion -- DecisionGuard's business-analyst brain.

A user asks one (often vague) business question. Before any statistics run, the
expensive model reads the question + the data dictionary and does two things:

  1. understand what the user actually wants (intent), and
  2. expand it into a small set of FOCUSED analytical questions, each answerable
     by a single StatGuard analysis loop.

Each focused question is then handed to StatGuard (cheap model + validated
plugins); their verified results are aggregated into one BI report. This split is
the whole point: the smart model decides WHAT to investigate at the business
level; StatGuard decides HOW to compute each piece correctly.

The expander is injectable (mirrors the narrative GenerateFn), so the parsing and
orchestration are unit-testable without an API key; the GPT-5.5 backend lives in
expansion/openai_backend.py.

Grounding rule: focused questions must reference only columns that exist in the
data dictionary. Even if a hallucinated column slipped through, StatGuard blocks
runs on unknown columns and the adapter filters blocked runs -- so a bad question
yields no fabricated claim, only a wasted call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterator, List


@dataclass
class FocusedQuestion:
    id: str
    question: str                  # natural language; handed verbatim to StatGuard
    rationale: str = ""            # why this matters (for the report / audit trail)
    expected_analysis: str = ""    # hint only: comparison|correlation|regression|proportion|estimate


@dataclass
class AnalysisPlan:
    original_question: str
    intent_summary: str            # the model's reading of what the user really wants
    questions: List[FocusedQuestion] = field(default_factory=list)

    def __iter__(self) -> Iterator[FocusedQuestion]:
        return iter(self.questions)

    def __len__(self) -> int:
        return len(self.questions)


# (user_question, data_dictionary_text) -> AnalysisPlan
ExpandFn = Callable[[str, str], AnalysisPlan]


def mock_clinic_expander(user_question: str, data_dictionary: str) -> AnalysisPlan:
    """Deterministic stand-in expander for offline tests/demos (no LLM).

    Returns a fixed three-question plan appropriate to a clinic dataset. The real
    expander (GPT-5.5) derives questions from the actual question + dictionary.
    """
    return AnalysisPlan(
        original_question=user_question,
        intent_summary=("The user wants to understand and compare clinic "
                        "performance on readmissions, including how large any "
                        "differences are and what relates to them."),
        questions=[
            FocusedQuestion(
                id="q1",
                question="Is the 30-day readmission rate (readmit_30d) different "
                         "between clinics (clinic), and how large is the gap?",
                rationale="Establishes whether clinics differ on the headline metric.",
                expected_analysis="comparison",
            ),
            FocusedQuestion(
                id="q2",
                question="Does average wait time (wait_minutes) differ between "
                         "clinics (clinic)?",
                rationale="Wait time is a candidate driver of readmission differences.",
                expected_analysis="comparison",
            ),
            FocusedQuestion(
                id="q3",
                question="Is patient satisfaction (satisfaction) associated with "
                         "the readmission rate (readmit_30d)?",
                rationale="Tests a plausible relationship for the narrative.",
                expected_analysis="correlation",
            ),
        ],
    )
