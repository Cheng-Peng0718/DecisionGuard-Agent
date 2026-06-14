"""
Adversarial gate tests -- the DecisionGuard analogue of StatGuard's carpet.

Each test injects a KNOWN fabrication into a draft and asserts the corresponding
gate catches it. This suite is what lets the project MEASURE its anti-fabrication
claim ('deterministic gates catch failure modes 1/2/3/5 at ~100%') rather than
assert it. New failure cases get added here as they are discovered, exactly like
the carpet matrix.

Run:  python -m pytest tests/ -q     (or: python tests/test_gates.py)
"""

from decisionguard.backend.mock_statguard import weekly_clinic_ledger
from decisionguard.claims.ledger import ClaimsLedger
from decisionguard.claims.schema import Claim
from decisionguard.narrative.gates import (
    has_rejections,
    run_all_gates,
    substitute,
)
from decisionguard.narrative.llm import NarrativeDraft, Segment


def _ledger():
    return weekly_clinic_ledger()


# -- failure mode (1): bare numeral -----------------------------------------

def test_bare_numeral_is_rejected():
    draft = NarrativeDraft([Segment("fact", "Readmissions hit 14.2% this week.", ["C1"])])
    findings = run_all_gates(draft, _ledger())
    assert any(f.gate == "bare_numeral" and f.severity == "reject" for f in findings)


def test_placeholder_number_is_allowed():
    draft = NarrativeDraft([Segment("fact", "Readmissions hit [[claim:C1:value]].", ["C1"])])
    findings = run_all_gates(draft, _ledger())
    assert not has_rejections(findings)


def test_spelled_out_number_is_allowed():
    # 'three' is fine; only digit characters are policed.
    draft = NarrativeDraft([Segment("fact", "Three clinics were above target.", [])])
    findings = run_all_gates(draft, _ledger())
    assert not has_rejections(findings)


def test_r_squared_explains_variation_is_not_causal():
    # "explains" describing MODEL FIT (grounded in a model_fit claim) is not a
    # causal claim, however GPT phrases the object -- "variation", "pattern", etc.
    led = ClaimsLedger([Claim("F", "model_fit", 0.04, "ratio", {"metric": "y"},
                              subject="fit", significant=True)])
    for text in [
        "The model explains only [[claim:F:value]] of the variation in readmissions.",
        "The simple model explains almost none of the returned pattern.",
        "The region view explains a slice of revenue variation.",
    ]:
        draft = NarrativeDraft([Segment("fact", text, ["F"])])
        assert not has_rejections(run_all_gates(draft, led)), text


def test_explains_without_model_fit_ground_is_rejected():
    # Same word, but grounded only in a comparison (no model_fit) -> a genuine
    # causal overreach that must still be caught.
    led = ClaimsLedger([Claim("C", "comparison", 9.0, "ratio",
                              {"segment": "A", "vs_segment": "B"}, subject="gap")])
    draft = NarrativeDraft([Segment("fact", "Staffing levels explains the readmission gap.", ["C"])])
    assert has_rejections(run_all_gates(draft, led))


def test_genuine_causal_still_rejected():
    led = ClaimsLedger([Claim("F", "model_fit", 0.01, "ratio", {"metric": "y"}, subject="fit")])
    draft = NarrativeDraft([Segment("fact", "Readmissions rose because of staffing cuts.", ["F"])])
    assert has_rejections(run_all_gates(draft, led))


def test_identifier_from_data_vocabulary_is_allowed():
    # A digit-bearing label that actually appears in the claims' data ("Clinic 7",
    # "readmit_30d") is a known identifier and must pass the numeral gate.
    led = ClaimsLedger([
        Claim("C1", "comparison", 0.06, "ratio",
              {"segment": "Clinic 7", "metric": "readmit_30d"}, subject="gap"),
    ])
    draft = NarrativeDraft([
        Segment("interpretation", "Clinic 7 trails the others on readmit_30d.", []),
    ])
    assert not has_rejections(run_all_gates(draft, led))


def test_unknown_name_with_digits_is_rejected():
    # The exploit the regex band-aid allowed: a fabricated figure disguised as a
    # name. "Index 42" is NOT in the data vocabulary, so its digits must be caught.
    led = ClaimsLedger([
        Claim("C1", "comparison", 0.06, "ratio",
              {"segment": "Clinic 7", "metric": "readmit_30d"}, subject="gap"),
    ])
    draft = NarrativeDraft([Segment("fact", "The Index 42 shows elevated risk.", ["C1"])])
    findings = run_all_gates(draft, led)
    assert any(f.gate == "bare_numeral" and f.severity == "reject" for f in findings)


def test_figure_next_to_known_label_is_still_rejected():
    # The excusal is per-label, not per-segment: a real figure beside a known label
    # is still policed.
    led = ClaimsLedger([
        Claim("C1", "comparison", 0.06, "ratio",
              {"segment": "Clinic 7", "metric": "readmit_30d"}, subject="gap"),
    ])
    draft = NarrativeDraft([Segment("fact", "Clinic 7's rate was 0.06 higher.", ["C1"])])
    findings = run_all_gates(draft, led)
    assert any(f.gate == "bare_numeral" and f.severity == "reject" for f in findings)


# -- failure mode (2): dangling reference -----------------------------------

def test_unknown_claim_reference_is_rejected():
    draft = NarrativeDraft([Segment("fact", "See [[claim:C99:value]].", ["C99"])])
    findings = run_all_gates(draft, _ledger())
    assert any(f.gate == "reference_validation" and f.severity == "reject" for f in findings)


def test_unknown_field_is_rejected():
    draft = NarrativeDraft([Segment("fact", "See [[claim:C1:nonsense]].", ["C1"])])
    findings = run_all_gates(draft, _ledger())
    assert any(f.gate == "reference_validation" and f.severity == "reject" for f in findings)


# -- failure mode (3): substitution correctness -----------------------------

def test_substitution_renders_unit_aware_value():
    led = _ledger()
    assert substitute("[[claim:C1:value]]", led) == "14.2%"
    assert substitute("[[claim:C4:value]]", led) == "4.1"          # score, no '%'
    assert substitute("[[claim:C1:entity]]", led) == "Clinic 7"    # place/unit only
    assert substitute("[[claim:C1:subject]]", led) == "Clinic 7's 30-day readmission rate"


def test_usd_formatting():
    led = ClaimsLedger([
        Claim(claim_id="M1", kind="point_estimate", value=1234567.5, unit="usd",
              entity={"metric": "revenue"}, period="2026-W23"),
    ])
    assert substitute("[[claim:M1:value]]", led) == "$1,234,567.50"


# -- failure mode (5): causal overreach -------------------------------------

def test_causal_in_fact_without_license_is_rejected():
    draft = NarrativeDraft([
        Segment("fact", "Readmissions rose because [[claim:C4:value]] satisfaction fell.",
                ["C3", "C4"]),
    ])
    findings = run_all_gates(draft, _ledger())
    assert any(f.gate == "causal" and f.severity == "reject" for f in findings)


def test_causal_in_interpretation_is_warn_not_reject():
    draft = NarrativeDraft([
        Segment("interpretation", "This may be because of staffing pressure.", []),
    ])
    findings = run_all_gates(draft, _ledger())
    causal = [f for f in findings if f.gate == "causal"]
    assert causal and all(f.severity == "warn" for f in causal)
    assert not has_rejections(findings)


def test_causal_allowed_when_claim_licenses_it():
    # A claim that explicitly supports causation (e.g. a designed experiment).
    led = ClaimsLedger([
        Claim(claim_id="E1", kind="test_result", value=3.0, unit="percent",
              entity={"metric": "conversion"}, period="2026-W23",
              supports_causal=True, p_value=0.01),
    ])
    draft = NarrativeDraft([
        Segment("fact", "The change drove a [[claim:E1:value]] lift in conversion.", ["E1"]),
    ])
    findings = run_all_gates(draft, led)
    assert not has_rejections(findings)


def _run_all():
    import sys
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    _run_all()
