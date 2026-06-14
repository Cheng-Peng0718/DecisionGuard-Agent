"""P3-B: Mode B human-in-the-loop wiring (deterministic parts, offline).

The live Streamlit approval UI is tested by hand; here we lock the parts that
don't need a model: the business translation of a pending review, the
escalate/resume state machine in run_statguard (against a stub StatGuard), and
investigate forwarding the review callback.
"""
import sys
import types

import numpy as np
import pandas as pd

from decisionguard.backend.statguard_adapter import translate_review
from decisionguard.expansion.plan import mock_clinic_expander
from decisionguard.narrative.template_narrator import template_narrator
from decisionguard.investigate import investigate


# --------------------------------------------------------------------------
# translate_review
# --------------------------------------------------------------------------
def test_translate_clean_drop():
    p = translate_review({
        "tool_name": "clean_data",
        "arguments": {"action_type": "drop", "columns": ["revenue"]},
        "reason": "Dropping rows would discard at least ~12% of the data.",
    })
    assert "drop rows" in p.lower()
    assert "revenue" in p
    assert "12%" in p


def test_translate_clean_impute():
    p = translate_review({
        "tool_name": "clean_data",
        "arguments": {"action_type": "impute", "columns": ["age"]},
        "reason": "Imputing `age` would fill ~40% of its values.",
    })
    assert "fill in missing" in p.lower()
    assert "age" in p


def test_translate_generic_tool():
    p = translate_review({"tool_name": "run_sql_query", "arguments": {}, "reason": "x"})
    assert "run_sql_query" in p


# --------------------------------------------------------------------------
# run_statguard Mode B: escalate/resume loop against a stub StatGuard
# --------------------------------------------------------------------------
def _install_stub_headless(monkeypatch, scripted, with_resume=True):
    """run_headless returns scripted[0]; each resume_headless returns the next.
    Records the approved flags passed to resume."""
    state = {"i": 1, "resume_approved": [], "run_kwargs": None}

    def run_headless(question, df, **kw):
        state["run_kwargs"] = kw
        return scripted[0]

    def resume_headless(thread_id, approved, workspace_dir, on_human_review="escalate"):
        state["resume_approved"].append(approved)
        r = scripted[state["i"]]
        state["i"] += 1
        return r

    m = types.ModuleType("core.headless")
    m.run_headless = run_headless
    if with_resume:
        m.resume_headless = resume_headless
    monkeypatch.setitem(sys.modules, "core.headless", m)
    import decisionguard.backend.statguard_adapter as ad
    monkeypatch.setattr(ad, "_HEADLESS_ON_EVENT", False, raising=False)
    return state


_PAUSE = {
    "status": "needs_review", "thread_id": "t1", "workspace_dir": "/ws",
    "review": {"tool_name": "clean_data",
               "arguments": {"action_type": "drop", "columns": ["x"]},
               "reason": "Dropping rows would discard at least ~30% of the data."},
}
_DONE = {"status": "done", "analysis_runs": [{"run_id": "r1", "tool_name": "x"}]}


def test_mode_b_approve_runs_and_resumes_true(monkeypatch):
    state = _install_stub_headless(monkeypatch, [_PAUSE, _DONE])
    from decisionguard.backend.statguard_adapter import run_statguard
    prompts = []

    def on_review(prompt, review):
        prompts.append(prompt)
        return True

    result = run_statguard("q", None, on_review=on_review)
    assert result["status"] == "done"
    assert state["resume_approved"] == [True]
    assert "drop rows" in prompts[0].lower() and "30%" in prompts[0]
    assert state["run_kwargs"]["on_human_review"] == "escalate"


def test_mode_b_reject_resumes_false(monkeypatch):
    state = _install_stub_headless(monkeypatch, [_PAUSE, _DONE])
    from decisionguard.backend.statguard_adapter import run_statguard
    result = run_statguard("q", None, on_review=lambda p, r: False)
    assert result["status"] == "done"
    assert state["resume_approved"] == [False]


def test_mode_b_handles_multiple_pauses(monkeypatch):
    state = _install_stub_headless(monkeypatch, [_PAUSE, _PAUSE, _DONE])
    from decisionguard.backend.statguard_adapter import run_statguard
    calls = {"n": 0}

    def on_review(prompt, review):
        calls["n"] += 1
        return True

    result = run_statguard("q", None, on_review=on_review)
    assert result["status"] == "done"
    assert calls["n"] == 2
    assert state["resume_approved"] == [True, True]


def test_mode_b_callback_error_is_fail_safe(monkeypatch):
    # If the review callback raises, we must NOT run the unconfirmed action.
    state = _install_stub_headless(monkeypatch, [_PAUSE, _DONE])
    from decisionguard.backend.statguard_adapter import run_statguard

    def on_review(prompt, review):
        raise RuntimeError("UI crashed")

    result = run_statguard("q", None, on_review=on_review)
    assert result["status"] == "done"
    assert state["resume_approved"] == [False]   # defaulted to reject


def test_mode_a_unchanged_without_on_review(monkeypatch):
    state = _install_stub_headless(monkeypatch, [_DONE])
    from decisionguard.backend.statguard_adapter import run_statguard
    result = run_statguard("q", None)            # no on_review
    assert result["status"] == "done"
    assert state["resume_approved"] == []        # resume never called
    assert state["run_kwargs"]["on_human_review"] == "approve"


def test_mode_b_degrades_without_resume_support(monkeypatch):
    # StatGuard too old (no resume_headless) -> fall back to automated mode.
    state = _install_stub_headless(monkeypatch, [_DONE], with_resume=False)
    from decisionguard.backend.statguard_adapter import run_statguard
    called = {"review": False}

    def on_review(prompt, review):
        called["review"] = True
        return True

    result = run_statguard("q", None, on_review=on_review)
    assert result["status"] == "done"
    assert called["review"] is False             # never asked; auto-fell-back


# --------------------------------------------------------------------------
# investigate forwards on_review (and logs a "review" trace event)
# --------------------------------------------------------------------------
def _ok_run():
    return {
        "run_id": "run_ok", "tool_name": "statistical_group_comparison",
        "status": "ok", "success": True,
        "arguments": {"target_col": "readmit_30d", "group_col": "clinic"},
        "metrics": {"method": "Welch t-test", "nobs": 200, "p_value": 0.0,
                    "significant_at_alpha": True, "top_group": "Clinic 7",
                    "lowest_group": "Clinic 3", "top_minus_lowest_mean_difference": 0.1,
                    "effect_size_name": "Hedges g", "effect_size": -1.0,
                    "effect_size_ci_low": -1.2, "effect_size_ci_high": -0.8},
        "metadata": {},
    }


def test_investigate_forwards_on_review_and_traces():
    df = pd.DataFrame({"clinic": ["Clinic 7", "Clinic 3"] * 50,
                       "readmit_30d": np.random.default_rng(0).integers(0, 2, 100)})
    seen = {"n": 0}

    def fake_run(q, df, on_review=None, **kw):
        # simulate StatGuard pausing once and asking the human
        if on_review is not None:
            on_review("StatGuard wants to drop rows. ~30%.", {"tool_name": "clean_data"})
        seen["n"] += 1
        return {"analysis_runs": [dict(_ok_run(), run_id=f"r{seen['n']}")]}

    events = []
    inv = investigate(
        "How are the clinics doing?", df,
        expand_fn=mock_clinic_expander,
        generate_fn=template_narrator,
        run_fn=fake_run,
        on_review=lambda prompt, review: True,
        on_trace=events.append,
    )
    assert any(e.get("stage") == "review" for e in events)
    assert inv.markdown
