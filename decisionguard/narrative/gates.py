"""
Anti-fabrication gates.

These are pure functions. They take a NarrativeDraft + ClaimsLedger and return
findings; they never call an LLM and never mutate global state. That makes them
unit-testable in isolation and reusable from any orchestration layer (a plain
pipeline today, LangGraph nodes later).

MVP floor implemented here:
    (1) bare-numeral detection      -- no literal figure may appear outside a placeholder
    (2) reference validation        -- every placeholder must resolve in the ledger
    (3) number substitution         -- deterministic value rendering
    (5) causal-language gate         -- causal connectives require a causal-licensing claim
    (9) verified/interpretation split -- handled at render time (see render.py)

Deferred to Phase 1: (4) direction consistency, (6) uncertainty injection,
(7) coverage audit, (8) LLM residual scan.

Design principle: FAIL CLOSED. A gate never silently passes a problem; it either
rejects, rewrites, or surfaces a visible marker.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from ..claims.ledger import ClaimsLedger
from .llm import NarrativeDraft, Segment

# [[claim:C1:value]] -> ("C1", "value")
PLACEHOLDER_RE = re.compile(r"\[\[claim:([A-Za-z0-9_]+):([A-Za-z0-9_]+)\]\]")

# Any run of digits (the thing a fabricated figure would be).
DIGIT_RE = re.compile(r"\d")

# A purely numeric/figure-like token -- never admitted to the label vocabulary, so
# a stray numeric entity value can never be used to whitelist digits.
_FIGURE_LIKE = re.compile(r"^[\d.,%+-]+$")


def digit_label_vocabulary(ledger: ClaimsLedger) -> list[str]:
    """Digit-bearing strings that are legitimate DATA LABELS, not figures.

    The numeral gate must let real identifiers through ("Clinic 7", "readmit_30d")
    while still catching fabricated results. Rather than guess from surface form,
    we build the set of allowed digit-bearing tokens from the data itself -- the
    entity values carried by the claims. A label the LLM did not get from the data
    (a smuggled "Index 42") is simply not in this set, so its digits are caught.

    Returned longest-first so multi-word labels are removed before their fragments.
    """
    vocab: set[str] = set()
    for claim in ledger:
        candidates: list[str] = []
        for value in claim.entity.values():
            if not isinstance(value, str):
                continue
            candidates.append(value)
            candidates.append(value.replace("_", " "))
            candidates.extend(part for part in value.split("_") if part)
        candidates.append(claim.entity_label())
        for cand in candidates:
            cand = cand.strip()
            if not cand or not DIGIT_RE.search(cand):
                continue  # only digit-bearing labels matter to this gate
            if _FIGURE_LIKE.match(cand):
                continue  # never whitelist a bare-number-looking token
            vocab.add(cand)
    return sorted(vocab, key=len, reverse=True)

# Causal connectives that assert X -> Y. Kept deliberately high-recall.
CAUSAL_PATTERNS = [
    r"\bbecause\b", r"\bdue to\b", r"\bcaused by\b", r"\bcaused\b",
    r"\bled to\b", r"\bdrove\b", r"\bdriven by\b", r"\bas a result of\b",
    r"\bowing to\b", r"\bthanks to\b", r"\bresulted in\b", r"\bexplains\b",
    r"\bon account of\b", r"\bthe reason\b",
]
CAUSAL_RE = re.compile("|".join(CAUSAL_PATTERNS), re.IGNORECASE)

# "explains" is the one causal cue that doubles as standard statistics vocabulary:
# a model "explains" / "accounts for" how much of an outcome it captures (R^2,
# pseudo-R^2). GPT phrases the object many ways -- "explains X of the variation",
# "explains almost none of the returned pattern", "accounts for the outcome" --
# so chasing the wording is whack-a-mole. Instead we license it by GROUNDING:
# when a segment whose only causal cue is "explains" is grounded in a model_fit
# claim, it is describing model fit, not asserting causation.
_MODEL_FIT_KINDS = {"model_fit"}


def _only_causal_cue_is_explains(text: str) -> bool:
    matched = [p for p in CAUSAL_PATTERNS if re.search(p, text, re.IGNORECASE)]
    return bool(matched) and all("explain" in p for p in matched)


def _has_model_fit_ground(seg, ledger) -> bool:
    return any((c := ledger.get(cid)) is not None and c.kind in _MODEL_FIT_KINDS
               for cid in seg.grounds)


Severity = Literal["reject", "warn"]


@dataclass
class Finding:
    gate: str
    severity: Severity
    segment_index: int
    message: str


# --------------------------------------------------------------------------
# (2) reference validation  +  (1) bare-numeral detection
# --------------------------------------------------------------------------

def check_references_and_numerals(draft: NarrativeDraft, ledger: ClaimsLedger) -> list[Finding]:
    findings: list[Finding] = []
    # Build the allowed digit-bearing label set once from the data behind the claims.
    vocab = digit_label_vocabulary(ledger)
    for i, seg in enumerate(draft.segments):
        # (2) every placeholder must resolve.
        for cid, fieldname in PLACEHOLDER_RE.findall(seg.text):
            claim = ledger.get(cid)
            if claim is None:
                findings.append(Finding(
                    gate="reference_validation", severity="reject", segment_index=i,
                    message=f"placeholder references unknown claim {cid!r}",
                ))
                continue
            if not claim.has_field(fieldname):
                findings.append(Finding(
                    gate="reference_validation", severity="reject", segment_index=i,
                    message=f"claim {cid} has no renderable field {fieldname!r}",
                ))

        # (1) no literal digit may survive outside a placeholder. First remove the
        # placeholders (verified figures) and the known data labels (identifiers);
        # any digit that remains is a genuine, unverified figure.
        stripped = PLACEHOLDER_RE.sub("", seg.text)
        for label in vocab:
            stripped = re.sub(re.escape(label), " ", stripped, flags=re.IGNORECASE)
        if DIGIT_RE.search(stripped):
            findings.append(Finding(
                gate="bare_numeral", severity="reject", segment_index=i,
                message=("literal number outside a placeholder; every figure must "
                         "be a [[claim:ID:field]] reference"),
            ))
    return findings


# --------------------------------------------------------------------------
# (5) causal-language gate
# --------------------------------------------------------------------------

def check_causal(draft: NarrativeDraft, ledger: ClaimsLedger) -> list[Finding]:
    """Flag causal connectives unless a grounding claim licenses causation.

    A `fact` segment using a causal connective is an overreach unless at least
    one of its grounding claims has supports_causal=True. Interpretation
    segments are permitted to speculate, but hard causal connectives in them are
    downgraded to a warning so a human/render layer can hedge them.
    """
    findings: list[Finding] = []
    for i, seg in enumerate(draft.segments):
        if not CAUSAL_RE.search(seg.text):
            continue
        # Model-fit "explains" (grounded in a model_fit claim) is not causation,
        # however GPT phrases the object. Only exempt when "explains" is the SOLE
        # causal cue -- a real connective like "because" alongside it is not
        # excused.
        if _only_causal_cue_is_explains(seg.text) and _has_model_fit_ground(seg, ledger):
            continue
        licensed = any(
            (c := ledger.get(cid)) is not None and c.supports_causal
            for cid in seg.grounds
        )
        if licensed:
            continue
        if seg.type == "fact":
            findings.append(Finding(
                gate="causal", severity="reject", segment_index=i,
                message=("causal claim stated as fact, but no grounding claim "
                         "supports causation (only association/levels are "
                         "available); rephrase as association or mark as "
                         "interpretation"),
            ))
        else:  # interpretation
            findings.append(Finding(
                gate="causal", severity="warn", segment_index=i,
                message=("causal language in an interpretation; render layer "
                         "should hedge ('may be associated with')"),
            ))
    return findings


# --------------------------------------------------------------------------
# (3) number substitution  (runs only after the reject-severity gates pass)
# --------------------------------------------------------------------------

def substitute(text: str, ledger: ClaimsLedger) -> str:
    def _repl(m: re.Match) -> str:
        cid, fieldname = m.group(1), m.group(2)
        claim = ledger.get(cid)
        if claim is None:
            # Should never happen post-validation; fail loud rather than emit junk.
            raise ValueError(f"substitute called with unresolved claim {cid}")
        return claim.display(fieldname)
    return PLACEHOLDER_RE.sub(_repl, text)


# --------------------------------------------------------------------------
# orchestration helper
# --------------------------------------------------------------------------

def run_all_gates(draft: NarrativeDraft, ledger: ClaimsLedger) -> list[Finding]:
    findings: list[Finding] = []
    findings += check_references_and_numerals(draft, ledger)
    findings += check_causal(draft, ledger)
    return findings


def has_rejections(findings: list[Finding]) -> bool:
    return any(f.severity == "reject" for f in findings)
