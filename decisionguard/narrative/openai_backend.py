"""
GPT-5.5 narrative backend.

Produces a structured NarrativeDraft from a real frontier model, enforcing the
same contract the gates rely on:

  * output is a JSON object {"segments": [...]},
  * every figure in `text` is a [[claim:ID:field]] placeholder, never a literal,
  * `fact` segments may only state what their grounding claims support,
  * causal language is forbidden in `fact` segments unless a grounding claim has
    supports_causal=true.

The model call uses the Responses API (recommended for GPT-5.5). Parsing is split
into a pure `parse_draft()` so it can be unit-tested without network access.

A design knob worth knowing about: `reveal_values`.
  * reveal_values=True  (default): the model sees the actual numbers, so it can
    write magnitude-aware narrative ("sharply higher" vs "slightly higher"). Gate
    (1) still rejects any literal number it might emit.
  * reveal_values=False: the model never sees a single number -- only claim IDs,
    units, direction and significance. It physically cannot fabricate a figure
    because it never had one. Stronger guarantee, blander narrative. This is the
    'LLM is a pointer, not a value' principle taken to its limit.
"""

from __future__ import annotations

import json
import re

from ..claims.ledger import ClaimsLedger
from .llm import NarrativeDraft, Segment

SYSTEM_PROMPT = """\
You are the narrative layer of DecisionGuard. You turn verified statistical
claims into a BUSINESS-INTELLIGENCE briefing for a busy executive or operational
decision-maker -- NOT a statistician. Think "what does the leader need to know and
do", not "here are the test results".

You DO NOT compute or invent any numbers. You only reference claims you are given.

Output format: return ONLY a JSON object, no prose around it, no code fences:
  {"segments": [
     {"type": "fact",           "text": "...", "grounds": ["C1", "C2"]},
     {"type": "interpretation", "text": "...", "grounds": []}
  ]}

WRITE FOR A LEADER:
- Open with the bottom line: the single most important takeaway, in plain English.
- Use everyday business language. Translate statistics into meaning. Do NOT use the
  words "odds ratio", "Hedges g", "rank-biserial", "effect size", "pseudo-R-squared",
  "coefficient", or "p-value" in your sentences. Say what they MEAN: "about 1.7
  times the odds", "a large gap", "a small, likely unimportant difference", "the
  measured factors explain almost none of the variation", "this difference is not
  statistically reliable".
- Synthesise. Combine related claims into one sentence; do NOT write one sentence
  per claim. A good briefing is a few rich sentences, not a list of metrics.
- State PRACTICAL significance, not just statistical: is a difference big or small
  in real-world terms? Such judgements belong in `interpretation` segments.
- End with an `interpretation` segment giving implications and a recommended next
  step or decision, clearly hedged.

REFERENCING NUMBERS:
- Reference the claim's `value` (and `ci`, `p_value` where it helps) and write the
  business meaning around it. Prefer `:value`. Do NOT lean on the technical
  `:subject` phrasing -- write your own plain wording instead.
- Name entities in plain English. The claim subjects already use readable labels
  ("wait time", "in-store", "satisfaction"); mirror that. NEVER write a raw schema
  token with underscores ("wait_minutes", "in_store", "readmit_30d") in prose --
  say "wait time", "in-store", "thirty-day readmission". Claim IDs (the part before
  the first `|`) are OPAQUE handles for placeholders only -- never lift words out
  of an ID into your sentence.
- For a fixed definitional number that is NOT a computed result -- e.g. a
  readmission window -- spell it as a word ("thirty-day readmissions"), never as
  digits.
- An ODDS RATIO near 1.0 means essentially no change in the odds. If an odds-ratio
  value is roughly 0.9-1.1 (especially when not statistically significant), say so
  qualitatively -- "no meaningful change in the odds", "essentially unrelated" --
  do NOT write "about 1 times the odds", which is meaningless.
- MODEL FIT: an OLS R^2 renders as a percentage ("explains 21% of the variation") --
  use it that way. A McFadden pseudo-R^2 is NOT a percent of variance, so cite it as
  the small value it is, not as a percentage. Either way, if the fit is essentially
  zero, say the model has almost no explanatory power instead of citing a tiny
  decimal like 0.0009.
- For the STRENGTH of a difference or effect, cite the magnitude WORD via
  [[claim:ID:magnitude]] ("a [[claim:ID:magnitude]] difference in wait times"),
  never a raw standardized effect-size number. For statistical reliability, use
  [[claim:ID:significant]] (renders "statistically significant" / "not
  statistically significant"). Only claims that list `magnitude` / `significant`
  among their fields carry them.

ANTI-FABRICATION HARD RULES (never violate):
1. Every figure in `text` MUST be a placeholder [[claim:ID:field]] using a field
   that claim has. NEVER write a literal digit. Spell out incidental counts as
   words ("three analyses"). If a value is tiny or essentially zero (a near-zero
   coefficient, a per-unit effect that rounds to nothing), do NOT cite the number
   at all -- say it qualitatively ("essentially no association", "no meaningful
   link", "barely moves it") with no placeholder. Citing an ugly "-0.0013" is
   worse than describing it.
2. A `fact` segment may state only what its grounding claims support; its `grounds`
   must be non-empty.
3. Do NOT assert causation in a `fact` segment (no "because", "due to", "caused",
   "led to", "drove", "as a result of") UNLESS a grounding claim has
   supports_causal=true. Causal suggestions go in a hedged `interpretation`
   segment ("one plausible reading is...").
4. `interpretation` segments are for cautious, clearly-uncertain readings and for
   recommendations; their `grounds` may be empty.
5. Be concise. Prefer four to seven segments. Do not pad.
"""


def serialize_ledger(ledger: ClaimsLedger, reveal_values: bool) -> str:
    """Render the ledger as a compact, model-readable table."""
    lines = []
    for c in ledger:
        fields = ["subject", "value", "period"]
        if c.vs_period:
            fields.append("vs_period")
        if c.ci is not None:
            fields.append("ci")
        if c.p_value is not None:
            fields.append("p_value")
        if c.magnitude:
            fields.append("magnitude")
        if c.significant is not None:
            fields.append("significant")
        value_repr = c.display("value") if reveal_values else "<hidden; reference via placeholder>"
        sig = f"p={c.p_value:g}" if c.p_value is not None else "p=n/a"
        mag = f" | magnitude={c.magnitude}" if c.magnitude else ""
        lines.append(
            f"{c.claim_id} | {c.subject or c.entity_label()} | value={value_repr} | "
            f"direction={c.direction or 'n/a'} | period={c.period or 'n/a'}"
            f"{(' | vs=' + c.vs_period) if c.vs_period else ''} | "
            f"{sig} | supports_causal={str(c.supports_causal).lower()} | "
            f"fields: {', '.join(fields)}"
            f"{mag}"
        )
    return "\n".join(lines)


def build_input(question: str, ledger: ClaimsLedger, reveal_values: bool) -> str:
    return (
        f"Business question:\n{question}\n\n"
        f"Available verified claims (use ONLY these; reference figures as "
        f"[[claim:ID:field]]):\n{serialize_ledger(ledger, reveal_values)}\n\n"
        f"Write the answer now as the JSON object described in your instructions."
    )


# --------------------------------------------------------------------------
# Parsing (pure, network-free, unit-tested)
# --------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def parse_draft(raw: str) -> NarrativeDraft:
    """Parse a model response into a NarrativeDraft, defensively.

    Tolerates code fences and leading/trailing prose by extracting the outermost
    JSON object. Raises ValueError with the raw text on failure so the caller can
    log and fail closed.
    """
    text = _FENCE_RE.sub("", raw).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"no JSON object found in model output:\n{raw}")
    blob = text[start:end + 1]
    try:
        data = json.loads(blob)
    except json.JSONDecodeError as e:
        raise ValueError(f"model output was not valid JSON ({e}):\n{raw}") from e

    segments_raw = data.get("segments")
    if not isinstance(segments_raw, list):
        raise ValueError(f"model output has no 'segments' list:\n{raw}")

    segments: list[Segment] = []
    for s in segments_raw:
        seg_type = s.get("type")
        if seg_type not in ("fact", "interpretation"):
            seg_type = "interpretation"  # unknown -> treat as unverified, fail closed
        grounds = s.get("grounds") or []
        if not isinstance(grounds, list):
            grounds = []
        segments.append(Segment(
            type=seg_type,
            text=str(s.get("text", "")),
            grounds=[str(g) for g in grounds],
        ))
    return NarrativeDraft(segments=segments)


# --------------------------------------------------------------------------
# The injectable generate_fn (lazy-imports openai so this module imports without it)
# --------------------------------------------------------------------------

def make_openai_generate_fn(
    model: str = "gpt-5.5",
    reasoning_effort: str = "medium",
    reveal_values: bool = True,
):
    """Return a GenerateFn that calls GPT-5.5 via the Responses API.

    Requires OPENAI_API_KEY in the environment and `pip install openai`.
    """
    def _generate(question: str, ledger: ClaimsLedger) -> NarrativeDraft:
        from openai import OpenAI  # lazy import

        client = OpenAI()
        resp = client.responses.create(
            model=model,
            instructions=SYSTEM_PROMPT,
            input=build_input(question, ledger, reveal_values),
            reasoning={"effort": reasoning_effort},
        )
        return parse_draft(resp.output_text)

    return _generate
