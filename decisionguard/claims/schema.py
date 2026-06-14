"""
Claim schema.

A Claim is the single verifiable anchor in the system. Every figure that
appears in a DecisionGuard narrative must be derivable from a Claim, or it is
treated as fabricated. This is the BI-narrative analogue of Tae Kim's
"evidence must be a verbatim substring of the source" check: here the source is
not text, it is a structured object produced by a deterministic computation
(StatGuard).

The fields are not decoration. Each one is an input to a specific gate:

    direction        -> gate (4) direction-consistency  (deferred to Phase 1)
    supports_causal  -> gate (5) causal-language闸门
    ci / p_value     -> gate (6) uncertainty injection   (deferred to Phase 1)
    entity / period  -> gate (9) binding + provenance
    source_*         -> gate (9) provenance footnotes
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


def _fmt_number(value: float, unit: str) -> str:
    """Deterministic, unit-aware rendering of a numeric value.

    This is the ONLY place a claim value becomes display text. The narrative
    LLM never formats numbers itself.
    """
    if unit == "percent":
        return f"{value:g}%"
    if unit == "proportion":
        # A 0-1 rate shown as a percentage: 0.185 -> 18.5%. A tiny but nonzero
        # rate shows "<0.1%" rather than rounding to a misleading "0%".
        pct = value * 100
        if value != 0 and round(pct, 1) == 0:
            return "<0.1%"
        return f"{round(pct, 1):g}%"
    if unit == "points":
        # A DIFFERENCE of two proportions is in percentage points, not percent:
        # 0.064 -> "6.4 percentage points".
        return f"{round(value * 100, 1):g} percentage points"
    if unit == "usd":
        # negative money reads as "-$3,576.01", not "$-3,576.01"
        return f"-${abs(value):,.2f}" if value < 0 else f"${value:,.2f}"
    if unit == "count":
        return f"{int(round(value)):,}"
    if unit == "days":
        return f"{value:g} days"
    if unit in ("ratio", "score"):
        rounded = round(value, 2)
        if rounded == 0:
            # Avoid a misleading "-0"/"0" for a small nonzero value: keep 2 sig figs.
            return "0" if value == 0 else f"{value:.2g}"
        return f"{rounded:g}"
    # Fallback: bare number with its unit appended.
    return f"{value:g} {unit}".strip()


@dataclass(frozen=True)
class Claim:
    claim_id: str
    kind: str                 # point_estimate | comparison | trend | test_result | proportion
    value: float
    unit: str                 # percent | usd | count | days | ratio | score

    # Binding metadata -- what this claim is ABOUT.
    entity: dict = field(default_factory=dict)   # {"clinic": "Clinic 7", "metric": "readmission_rate"}
    # Pre-rendered subject phrase the narrative references via [[claim:ID:subject]].
    subject: str = ""
    period: str = ""                             # "2026-W23"
    vs_period: str = ""                          # "2026-W19:W22" (comparison baseline, optional)

    # Direction of change (None for level claims that aren't a change).
    direction: Optional[str] = None              # increase | decrease | no_change

    # Uncertainty.
    ci: Optional[tuple] = None                   # (low, high)
    p_value: Optional[float] = None
    n: Optional[int] = None

    # Qualitative interpretation carried (structured) from the engine so it stays
    # citable and auditable -- the narrator references these instead of inventing
    # words for a raw effect size. Both are computed deterministically by StatGuard.
    magnitude: Optional[str] = None              # "negligible" | "small" | "medium" | "large"
    significant: Optional[bool] = None           # reliable at the engine's alpha

    # The honesty switch. A statistical claim almost never licenses a causal
    # statement; this defaults to False and the causal gate enforces it.
    supports_causal: bool = False

    # Provenance -- for the audit trail / footnotes.
    source_plugin: str = ""
    source_query: str = ""

    # ---- rendering -------------------------------------------------------

    def display(self, field_name: str) -> str:
        """Return display text for a referenced field.

        Used by gate (3) number substitution. Supported field names map to the
        placeholder syntax [[claim:ID:field]].
        """
        if field_name == "value":
            return _fmt_number(self.value, self.unit)
        if field_name == "subject":
            return self.subject or self.entity_label()
        if field_name == "entity":
            return self.entity_label()
        if field_name == "metric":
            return str(self.entity.get("metric", "")).replace("_", " ")
        if field_name == "period":
            return self.period
        if field_name == "vs_period":
            return self.vs_period
        if field_name == "ci":
            if self.ci is None:
                return ""
            lo, hi = self.ci
            return f"[{_fmt_number(lo, self.unit)}, {_fmt_number(hi, self.unit)}]"
        if field_name == "magnitude":
            return self.magnitude or ""
        if field_name == "significant":
            if self.significant is None:
                return ""
            return "statistically significant" if self.significant else "not statistically significant"
        if field_name == "p_value":
            if self.p_value is None:
                return ""
            return "< 0.001" if self.p_value < 0.001 else f"{self.p_value:.3g}"
        raise KeyError(f"Claim {self.claim_id} has no renderable field {field_name!r}")

    def entity_label(self) -> str:
        """Human label for the entity's PLACE/UNIT only (not the metric)."""
        parts = []
        for key in ("clinic", "department", "region", "segment", "product"):
            if key in self.entity:
                parts.append(str(self.entity[key]))
        return " ".join(parts) if parts else self.claim_id

    def has_field(self, field_name: str) -> bool:
        try:
            self.display(field_name)
            return True
        except KeyError:
            return False
        except Exception:
            # Field exists but is empty/None -> still a valid reference target.
            return True
