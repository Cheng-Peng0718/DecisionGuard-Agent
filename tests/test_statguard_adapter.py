"""
Offline test for the StatGuard adapter (no live StatGuard call, no API key).

Uses fixtures shaped exactly like real StatGuard analysis_runs (captured from a
real headless run): one blocked attempt + one successful group comparison. Asserts
the mapper drops the blocked run, builds correct DG claims, and that those claims
flow through the deterministic narrator + gates cleanly.
"""

from decisionguard.backend.statguard_adapter import claims_from_runs
from decisionguard.claims.ledger import ClaimsLedger
from decisionguard.narrative.pipeline import answer_ad_hoc_question
from decisionguard.narrative.template_narrator import template_narrator


# A blocked attempt: supervisor used a wrong column name first. metrics is just
# {status, success}; metadata flags it. The mapper must drop this.
BLOCKED_RUN = {
    "run_id": "run_aaaaaaaa",
    "tool_name": "statistical_group_comparison",
    "status": "blocked",
    "success": False,
    "arguments": {"target_col": "readmission_rate", "group_col": "clinic"},
    "metrics": {"status": "blocked", "success": False},
    "metadata": {"blocked_or_failed": True},
}

# A successful group comparison. metrics is the REAL extract() output shape:
# top/lowest framing, mean-diff CI absent, effect-size CI present.
OK_RUN = {
    "run_id": "run_dc4c77fb",
    "tool_name": "statistical_group_comparison",
    "status": "ok",
    "success": True,
    "arguments": {"target_col": "readmit_30d", "group_col": "clinic"},
    "metrics": {
        "method": "Welch independent two-sample t-test",
        "alpha": 0.05,
        "nobs": 400,
        "p_value": 0.0,
        "significant_at_alpha": True,
        "top_group": "Clinic 7",
        "top_group_mean": 0.138317,
        "lowest_group": "Clinic 3",
        "lowest_group_mean": 0.086476,
        "top_minus_lowest_mean_difference": 0.051841,
        "effect_size_name": "Hedges g",
        "effect_size": -1.13432,
        "effect_size_ci_low": -1.344594,
        "effect_size_ci_high": -0.92281,
        "effect_size_magnitude": "large",
        "t_statistic": -11.36463,
        "degrees_of_freedom": 397.593102,
        "mean_difference_group1_minus_group2": None,   # dropped by extract()
        "mean_difference_ci_low": None,
        "mean_difference_ci_high": None,
    },
    "metadata": {},
}


def test_blocked_run_is_filtered():
    claims = claims_from_runs([BLOCKED_RUN])
    assert claims == []


def test_group_comparison_maps_to_two_claims():
    claims = claims_from_runs([OK_RUN])
    kinds = {c.kind for c in claims}
    assert kinds == {"comparison", "effect_size"}


def test_comparison_claim_fields():
    claims = claims_from_runs([OK_RUN])
    cmp = next(c for c in claims if c.kind == "comparison")
    assert abs(cmp.value - 0.051841) < 1e-9
    assert cmp.subject == "the readmit 30d gap between Clinic 7 and Clinic 3"
    assert cmp.direction == "increase"
    assert cmp.p_value == 0.0
    assert cmp.n == 400
    assert cmp.supports_causal is False
    assert cmp.ci is None                 # SG drops mean-diff CI from metrics


def test_effect_size_claim_has_ci():
    claims = claims_from_runs([OK_RUN])
    es = next(c for c in claims if c.kind == "effect_size")
    assert es.ci is not None
    assert abs(es.ci[0] - (-1.344594)) < 1e-9
    assert abs(es.ci[1] - (-0.92281)) < 1e-9
    assert es.supports_causal is False


def test_effect_size_carries_magnitude_and_significance():
    # The qualitative interpretation StatGuard already computes must reach the claim
    # as citable fields, so the narrator says "a large difference" not "-1.13".
    claims = claims_from_runs([OK_RUN])
    es = next(c for c in claims if c.kind == "effect_size")
    cmp = next(c for c in claims if c.kind == "comparison")
    assert es.magnitude == "large"
    assert es.display("magnitude") == "large"
    assert es.significant is True and cmp.significant is True
    assert cmp.display("significant") == "statistically significant"


def test_comparison_entity_carries_both_groups():
    # Both compared groups must be in the entity so the numeral gate's data
    # vocabulary recognises the reference group ("Clinic 3"), not just the top one.
    cmp = next(c for c in claims_from_runs([OK_RUN]) if c.kind == "comparison")
    assert cmp.entity.get("segment") == "Clinic 7"
    assert cmp.entity.get("vs_segment") == "Clinic 3"


def test_small_coefficient_does_not_render_negative_zero():
    from decisionguard.claims.schema import _fmt_number
    assert _fmt_number(-0.001261, "ratio") == "-0.0013"
    assert _fmt_number(-0.0, "ratio") == "0"
    assert _fmt_number(0.059, "ratio") == "0.06"


def test_full_chain_through_gates_is_clean():
    """Mapped claims -> narrator -> gates produces a report with no rejections."""
    runs = [BLOCKED_RUN, OK_RUN]            # blocked one present; must be ignored
    ledger = ClaimsLedger(claims_from_runs(runs))
    result = answer_ad_hoc_question(
        "How do Clinic 7 and Clinic 3 compare on readmissions?",
        ledger, template_narrator)
    # No gate should reject a faithfully-narrated, provenance-bound claim set.
    rejections = [f for f in result.findings if f.severity == "reject"]
    assert not rejections, f"unexpected rejections: {rejections}"
    assert "Clinic 7" in result.markdown
    assert "raw_v1" not in result.markdown  # sanity: not leaking version ids


if __name__ == "__main__":
    # Allow running directly for a quick visual check.
    ledger = ClaimsLedger(claims_from_runs([BLOCKED_RUN, OK_RUN]))
    out = answer_ad_hoc_question(
        "How do Clinic 7 and Clinic 3 compare on readmissions?",
        ledger, template_narrator)
    print(f"claims mapped: {len(list(ledger))} (blocked run filtered)")
    print("=" * 64)
    print(out.markdown)


# ---- correlation / regression / logistic mappers (real-shape fixtures) -----

CORR_RUN = {
    "run_id": "run_corr", "tool_name": "run_correlation_test",
    "status": "ok", "success": True,
    "arguments": {"x_col": "wait_minutes", "y_col": "readmit_30d", "method": "pearson"},
    "metrics": {"correlation": 0.30, "ci_lower": 0.22, "ci_upper": 0.38,
                "p_value": 0.001, "nobs": 600,
                "method_label": "Pearson product-moment correlation",
                "correlation_magnitude": "moderate", "significant_at_alpha": True},
    "tables": {}, "metadata": {},
}

REG_RUN = {
    "run_id": "run_reg", "tool_name": "run_multiple_regression",
    "status": "ok", "success": True,
    "arguments": {"target_col": "readmit_30d", "feature_cols": ["wait_minutes", "satisfaction"]},
    "metrics": {"r_squared": 0.0015, "f_p_value": 0.6467, "nobs": 600},
    "tables": {"coef_table": [
        {"term": "const", "coef": 0.226349, "p_value": 0.088, "ci_lower": -0.034, "ci_upper": 0.487},
        {"term": "wait_minutes", "coef": -0.00019, "p_value": 0.892, "ci_lower": -0.0029, "ci_upper": 0.0026},
        {"term": "satisfaction", "coef": -0.024794, "p_value": 0.351, "ci_lower": -0.077, "ci_upper": 0.027},
    ]},
    "metadata": {},
}

LOG_RUN = {
    "run_id": "run_log", "tool_name": "run_logistic_regression",
    "status": "ok", "success": True,
    "arguments": {"target_col": "readmit_30d", "feature_cols": ["clinic", "wait_minutes", "satisfaction"]},
    "metrics": {"pseudo_r2_mcfadden": 0.0073, "lr_test_p_value": 0.3747, "n_obs": 600},
    "tables": {"coefficients": [
        {"term": "const", "odds_ratio": 0.2515, "or_ci_low": 0.018, "or_ci_high": 3.51, "p_value": 0.3},
        {"term": "clinic_Clinic 7", "odds_ratio": 1.5672, "or_ci_low": 0.870, "or_ci_high": 2.824, "p_value": 0.069},
        {"term": "wait_minutes", "odds_ratio": 0.9891, "or_ci_low": 0.960, "or_ci_high": 1.019, "p_value": 0.45},
        {"term": "satisfaction", "odds_ratio": 0.8870, "or_ci_low": 0.516, "or_ci_high": 1.525, "p_value": 0.66},
    ]},
    "metadata": {},
}


def test_correlation_maps_one_claim():
    c = claims_from_runs([CORR_RUN])
    assert len(c) == 1 and c[0].kind == "correlation"
    assert c[0].value == 0.30 and c[0].ci == (0.22, 0.38)
    assert c[0].direction == "increase" and c[0].n == 600


def test_regression_maps_coefficients_plus_fit():
    c = claims_from_runs([REG_RUN])
    kinds = [x.kind for x in c]
    assert kinds.count("regression_coefficient") == 2     # const skipped
    assert kinds.count("model_fit") == 1
    wait = next(x for x in c if x.entity.get("predictor") == "wait_minutes")
    assert wait.value == -0.00019 and wait.direction == "decrease"
    assert wait.p_value == 0.892 and wait.ci == (-0.0029, 0.0026)


def test_logistic_maps_odds_ratios_plus_fit():
    c = claims_from_runs([LOG_RUN])
    ors = [x for x in c if x.kind == "odds_ratio"]
    assert len(ors) == 3                                  # const skipped
    clinic = next(x for x in ors if "Clinic 7" in x.entity.get("predictor", ""))
    assert clinic.value == 1.5672 and clinic.direction == "increase"   # OR > 1
    wait = next(x for x in ors if x.entity.get("predictor") == "wait_minutes")
    assert wait.direction == "decrease"                   # OR < 1
    assert any(x.kind == "model_fit" for x in c)


def test_mixed_investigation_all_tools_flow_through_gates():
    """A full 4-tool investigation (group + correlation + regression + logistic)
    maps and narrates without any gate rejection."""
    runs = [OK_RUN, CORR_RUN, REG_RUN, LOG_RUN]
    ledger = ClaimsLedger(claims_from_runs(runs))
    assert len(list(ledger)) == 2 + 1 + 3 + 4             # cmp+es, corr, 2coef+fit, 3or+fit
    result = answer_ad_hoc_question(
        "What drives readmissions across clinics?", ledger, template_narrator)
    rejections = [f for f in result.findings if f.severity == "reject"]
    assert not rejections
