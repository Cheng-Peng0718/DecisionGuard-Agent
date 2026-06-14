"""
GPT-5.5 backend for question expansion (Responses API).

Mirrors narrative/openai_backend.py: a strict JSON contract, a defensive parser,
and a factory that returns an ExpandFn. The model never computes statistics; it
only decides which focused questions to ask.
"""

from __future__ import annotations

import json
import re

from .plan import AnalysisPlan, ExpandFn, FocusedQuestion

SYSTEM_PROMPT = """\
You are the planning brain of a business-intelligence system. A downstream
statistical engine (StatGuard) will answer focused questions; YOU decide which
questions to ask. You never compute statistics yourself.

Given a user's business question and a data dictionary, do two things:
1. Summarise what the user actually wants (intent_summary).
2. Expand it into 2-5 FOCUSED analytical questions. Each question must:
   - be answerable by a SINGLE statistical analysis (a comparison, a correlation,
     a proportion, an estimate, or one regression),
   - reference ONLY columns that appear in the data dictionary, by their exact
     column name (in parentheses) so the engine routes correctly,
   - be genuinely useful for a decision -- prefer questions that quantify
     differences, test plausible drivers, or surface actionable structure.

Do not invent columns. Do not ask compound questions. Fewer, sharper questions
are better than many vague ones.

Return ONLY a JSON object, no prose, no code fences, in exactly this shape:
{
  "intent_summary": "string",
  "questions": [
    {
      "id": "q1",
      "question": "string referencing real column names",
      "rationale": "one sentence on why this matters",
      "expected_analysis": "comparison|correlation|regression|proportion|estimate"
    }
  ]
}
"""


def build_input(user_question: str, data_dictionary: str) -> str:
    return (f"User question:\n{user_question}\n\n"
            f"Data dictionary:\n{data_dictionary}\n\n"
            f"Produce the focused analytical plan as JSON.")


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def parse_plan(raw: str, original_question: str) -> AnalysisPlan:
    """Parse the model's JSON into an AnalysisPlan. Defensive against fences and
    missing fields; raises ValueError on unrecoverable output."""
    blob = _FENCE_RE.sub("", raw or "").strip()
    try:
        data = json.loads(blob)
    except json.JSONDecodeError as e:
        raise ValueError(f"expander did not return valid JSON: {e}") from e

    raw_qs = data.get("questions", []) or []
    questions = []
    for i, q in enumerate(raw_qs):
        if not isinstance(q, dict):
            continue
        text = (q.get("question") or "").strip()
        if not text:
            continue
        questions.append(FocusedQuestion(
            id=str(q.get("id") or f"q{i + 1}"),
            question=text,
            rationale=(q.get("rationale") or "").strip(),
            expected_analysis=(q.get("expected_analysis") or "").strip(),
        ))

    if not questions:
        raise ValueError("expander returned no usable questions")

    return AnalysisPlan(
        original_question=original_question,
        intent_summary=(data.get("intent_summary") or "").strip(),
        questions=questions,
    )


def make_openai_expand_fn(model: str = "gpt-5.5",
                          reasoning_effort: str = "medium",
                          max_questions: int = 5) -> ExpandFn:
    """Return an ExpandFn that calls GPT-5.5 via the Responses API.

    Requires OPENAI_API_KEY and `pip install openai`.
    """
    def _expand(user_question: str, data_dictionary: str) -> AnalysisPlan:
        from openai import OpenAI  # lazy import

        client = OpenAI()
        resp = client.responses.create(
            model=model,
            instructions=SYSTEM_PROMPT,
            input=build_input(user_question, data_dictionary),
            reasoning={"effort": reasoning_effort},
        )
        plan = parse_plan(resp.output_text, user_question)
        # Hard cap to control cost (each question is a full StatGuard run).
        plan.questions = plan.questions[:max_questions]
        return plan

    return _expand
