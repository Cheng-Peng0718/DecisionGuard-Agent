"""DecisionGuard forces a deterministic data-quality diagnosis once per dataset,
before the analysis loop. It informs (trace + Investigation.diagnosis) and never
blocks; if the installed StatGuard predates core.data_prep, it degrades silently.
"""
import numpy as np
import pandas as pd
import pytest

from decisionguard.expansion.plan import mock_clinic_expander
from decisionguard.narrative.template_narrator import template_narrator
from decisionguard.investigate import investigate


_CALLS = {"n": 0}


def _reset():
    _CALLS["n"] = 0


def _fake_run(question, _df, **_kw):
    _CALLS["n"] += 1
    rid = f"r{_CALLS['n']}"
    return {"analysis_runs": [{
        "run_id": rid, "tool_name": "statistical_group_comparison",
        "status": "ok", "success": True,
        "arguments": {"target_col": "readmit_30d", "group_col": "clinic"},
        "metrics": {
            "method": "Welch independent two-sample t-test", "nobs": 300,
            "p_value": 0.0, "significant_at_alpha": True,
            "top_group": "Clinic 7", "lowest_group": "Clinic 3",
            "top_minus_lowest_mean_difference": 0.1,
            "effect_size_name": "Hedges g", "effect_size": -1.0,
            "effect_size_ci_low": -1.2, "effect_size_ci_high": -0.8,
        },
        "metadata": {},
    }]}


@pytest.fixture
def messy_df():
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame({
        "clinic": rng.choice(["Clinic 7", "Clinic 3"], size=n),
        "readmit_30d": rng.integers(0, 2, size=n),
        "revenue": [f"{v:,}" for v in rng.integers(800, 5000, size=n)],  # text numbers
        "site_code": ["X"] * n,            # constant column
    })


def test_diagnosis_is_forced_and_runs_before_analysis(messy_df):
    _reset()
    events = []
    inv = investigate(
        "How are the clinics performing?", messy_df,
        expand_fn=mock_clinic_expander,
        generate_fn=template_narrator,
        run_fn=_fake_run,
        on_trace=events.append,
    )

    # Investigation carries the diagnosis.
    assert inv.diagnosis, "diagnosis should be populated"
    assert inv.diagnosis["n_issues"] >= 2     # text-numeric + constant column

    stages = [e.get("stage") for e in events]
    assert "diagnose" in stages
    # it runs ONCE, and before any analysis.
    assert stages.count("diagnose") == 1
    assert stages.index("diagnose") < stages.index("analyze")

    diag_ev = next(e for e in events if e.get("stage") == "diagnose")
    issues = {i["issue"] for i in diag_ev["issues"]}
    assert "numeric_stored_as_text" in issues
    assert "constant_column" in issues


def test_diagnosis_informs_but_does_not_block(messy_df):
    _reset()
    # Despite quality issues, the analysis still runs and produces a report.
    inv = investigate(
        "How are the clinics performing?", messy_df,
        expand_fn=mock_clinic_expander,
        generate_fn=template_narrator,
        run_fn=_fake_run,
    )
    assert inv.n_runs > 0
    assert inv.markdown                       # a report was still produced


def test_degrades_gracefully_without_data_prep(messy_df, monkeypatch):
    _reset()
    import core.data_prep as dp
    monkeypatch.setattr(dp, "diagnose_dataframe",
                        lambda *a, **k: (_ for _ in ()).throw(ImportError("no SG")))
    inv = investigate(
        "How are the clinics performing?", messy_df,
        expand_fn=mock_clinic_expander,
        generate_fn=template_narrator,
        run_fn=_fake_run,
    )
    # No crash; diagnosis empty; analysis still ran.
    assert inv.diagnosis == {}
    assert inv.n_runs > 0
