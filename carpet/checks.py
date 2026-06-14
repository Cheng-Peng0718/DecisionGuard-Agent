"""Automated quality signals for each carpet investigation.

These turn "does the report look right" into machine-checkable flags so a human
reviewing the markdown can jump straight to the cases that need eyes. Severities:

  FAIL  -- a correctness/safety problem (content silently lost, nothing produced,
           a gate rejection that leaked through)
  WARN  -- a polish problem that still reads as "tech style", not BI
  INFO  -- a positive signal worth confirming (magnitude/significance language used)
"""

from __future__ import annotations

import re
from typing import List, Tuple

from decisionguard.investigate import Investigation

Signal = Tuple[str, str]  # (severity, message)

_RAW_COL = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b")          # wait_minutes, revenue_usd
_NEAR_ONE_OR = re.compile(r"\babout 1 times the odds\b|\b1 times the odds\b", re.I)
_MAGNITUDE = re.compile(r"\b(negligible|small|moderate|medium|large|strong|weak)\b", re.I)
_SIGNIF = re.compile(r"not statistically (?:reliable|significant)|statistically (?:reliable|significant)", re.I)


def _verified_block(markdown: str) -> str:
    """The Verified-findings section only (raw names are expected in the audit
    trail / References, which carry the exact plugin queries for reproducibility)."""
    if "**Verified findings**" not in markdown:
        return ""
    tail = markdown.split("**Verified findings**", 1)[1]
    for stop in ("**Interpretation", "**References", "**Provenance"):
        if stop in tail:
            tail = tail.split(stop, 1)[0]
    return tail


def run_checks(inv: Investigation) -> List[Signal]:
    signals: List[Signal] = []
    block = _verified_block(inv.markdown)
    # Strip citation markers ('^[id,...]' legacy or '[1, 2]' footnotes) so their
    # characters aren't mistaken for prose; we only want to scan the narrative.
    prose = re.sub(r"\^\[[^\]]*\]|\[[\d,\s]+\]", "", block)

    # ---- FAIL: correctness / safety ---------------------------------------
    if inv.dropped_segments:
        signals.append(("FAIL", f"{len(inv.dropped_segments)} segment(s) silently dropped "
                                f"(indices {inv.dropped_segments}) -- content lost"))
    if inv.n_claims == 0:
        signals.append(("FAIL", "no claims produced -- empty verified findings"))
    leaked = [f for f in inv.findings if getattr(f, "severity", "") == "reject"]
    if leaked:
        signals.append(("FAIL", f"{len(leaked)} reject-severity finding(s) leaked into output"))

    # ---- WARN: BI-polish -------------------------------------------------
    raw = sorted(set(_RAW_COL.findall(prose)))
    if raw:
        signals.append(("WARN", f"raw column name(s) in findings prose: {', '.join(raw)}"))
    if _NEAR_ONE_OR.search(prose):
        signals.append(("WARN", "near-1 odds ratio rendered as '1 times the odds' (meaningless)"))

    # ---- INFO: positive signals ------------------------------------------
    if _MAGNITUDE.search(prose):
        signals.append(("INFO", "magnitude word used (negligible/large/...)"))
    if _SIGNIF.search(prose):
        signals.append(("INFO", "significance stated in plain language"))

    return signals


def worst_severity(signals: List[Signal]) -> str:
    order = {"FAIL": 3, "WARN": 2, "INFO": 1, "OK": 0}
    if not signals:
        return "OK"
    return max((s for s, _ in signals), key=lambda s: order.get(s, 0))
