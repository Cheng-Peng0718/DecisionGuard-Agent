"""
Offline tests for the expansion layer and the investigate orchestrator.

No API key, no live StatGuard: the expander is a canned-JSON parser test + the
mock expander; the orchestration uses a fake StatGuard runner returning real-shape
run dicts.
"""

import numpy as np
import pandas as pd
import pytest

from decisionguard.expansion.openai_backend import parse_plan
from decisionguard.expansion.plan import AnalysisPlan, mock_clinic_expander
from decisionguard.investigate import investigate
from decisionguard.narrative.template_narrator import template_narrator


# ---- expander parsing ------------------------------------------------------

GOOD_JSON = """
{
  "intent_summary": "Compare clinics on readmission and find drivers.",
  "questions": [
    {"id": "q1", "question": "Is readmit_30d different between clinic groups?",
     "rationale": "Headline metric.", "expected_analysis": "comparison"},
    {"id": "q2", "question": "Is wait_minutes associated with readmit_30d?",
     "rationale": "Driver check.", "expected_analysis": "correlation"}
  ]
}
"""


def test_parse_plan_basic():
    plan = parse_plan(GOOD_JSON, "How are the clinics doing?")
    assert isinstance(plan, AnalysisPlan)
    assert plan.original_question == "How are the clinics doing?"
    assert len(plan) == 2
    assert plan.questions[0].expected_analysis == "comparison"


def test_parse_plan_strips_code_fences():
    fenced = "```json\n" + GOOD_JSON + "\n```"
    plan = parse_plan(fenced, "q")
    assert len(plan) == 2


def test_parse_plan_skips_empty_questions():
    j = '{"intent_summary":"x","questions":[{"id":"q1","question":""},' \
        '{"id":"q2","question":"Real question about readmit_30d?"}]}'
    plan = parse_plan(j, "q")
    assert len(plan) == 1


def test_parse_plan_rejects_garbage():
    with pytest.raises(ValueError):
        parse_plan("not json at all", "q")
    with pytest.raises(ValueError):
        parse_plan('{"intent_summary":"x","questions":[]}', "q")


def test_mock_expander_shape():
    plan = mock_clinic_expander("How are the clinics doing?", "table data ...")
    assert len(plan) == 3
    assert all(q.question for q in plan)


# ---- full orchestration with a fake StatGuard runner -----------------------

def _ok_run(rid, target, top, low, diff, es):
    return {
        "run_id": rid, "tool_name": "statistical_group_comparison",
        "status": "ok", "success": True,
        "arguments": {"target_col": target, "group_col": "clinic"},
        "metrics": {
            "method": "Welch independent two-sample t-test", "nobs": 400,
            "p_value": 0.0, "significant_at_alpha": True,
            "top_group": top, "lowest_group": low,
            "top_minus_lowest_mean_difference": diff,
            "effect_size_name": "Hedges g", "effect_size": es,
            "effect_size_ci_low": es - 0.2, "effect_size_ci_high": es + 0.2,
        },
        "metadata": {},
    }


def _blocked_run():
    return {
        "run_id": "run_blocked", "tool_name": "statistical_group_comparison",
        "status": "blocked", "success": False,
        "arguments": {"target_col": "nonexistent", "group_col": "clinic"},
        "metrics": {"status": "blocked", "success": False},
        "metadata": {"blocked_or_failed": True},
    }


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 300
    return pd.DataFrame({
        "clinic": rng.choice(["Clinic 7", "Clinic 3"], size=n),
        "readmit_30d": rng.integers(0, 2, size=n),
        "wait_minutes": rng.normal(35, 8, size=n),
        "satisfaction": rng.normal(4.3, 0.4, size=n),
    })


def test_investigate_aggregates_multiple_questions(df):
    # Fake runner: each focused question yields one ok run (+ a blocked attempt).
    calls = {"n": 0}

    def fake_run(question, _df):
        calls["n"] += 1
        i = calls["n"]
        return {"analysis_runs": [
            _blocked_run(),
            _ok_run(f"run_{i}", "readmit_30d", "Clinic 7", "Clinic 3",
                    0.05 * i, -1.1),
        ]}

    inv = investigate(
        "How are the clinics performing on readmissions?", df,
        expand_fn=mock_clinic_expander,
        generate_fn=template_narrator,
        run_fn=fake_run,
    )

    # mock expander -> 3 questions -> 3 fake runs each with 1 blocked + 1 ok
    assert calls["n"] == 3
    assert inv.n_runs == 6                 # 3 questions x 2 runs
    assert inv.n_claims == 6               # 3 ok runs x 2 claims (cmp + es)
    assert "Verified findings" in inv.markdown
    rejections = [f for f in inv.findings if f.severity == "reject"]
    assert not rejections


def test_investigate_handles_empty_results(df):
    def empty_run(question, _df):
        return {"analysis_runs": [_blocked_run()]}   # all blocked

    inv = investigate(
        "Compare the clinics.", df,
        expand_fn=mock_clinic_expander,
        generate_fn=template_narrator,
        run_fn=empty_run,
    )
    assert inv.n_claims == 0                # everything filtered
    # Report still renders without crashing.
    assert isinstance(inv.markdown, str)
