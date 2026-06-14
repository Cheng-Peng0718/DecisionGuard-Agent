"""Deterministic Mode B carpet example -- no live model, no human, $0.

Shows how to lock the human-in-the-loop wiring in the carpet: a mock run_fn that
PAUSES (calls on_review) exactly like StatGuard would on a destructive clean
step, driven by a SCRIPTED on_review (approve-all / reject-all). Fold this
pattern into carpet/run.py (thread `on_review` through run_one) and add a
case in carpet/cases.py for a permanent regression.

Run directly:  python -m carpet.mode_b_example
"""
import numpy as np
import pandas as pd

from decisionguard.backend.statguard_adapter import translate_review
from decisionguard.expansion.plan import mock_clinic_expander
from decisionguard.investigate import investigate
from decisionguard.narrative.template_narrator import template_narrator


def pausing_mock_run_fn(question, df, *, on_review=None, on_event=None, **kw):
    """Stand-in for StatGuard that proposes a destructive drop and, in Mode B,
    asks before 'running' it. Deterministic: no model, no real cleaning."""
    cleaned = True
    if on_review is not None:
        review = {
            "tool_name": "clean_data",
            "arguments": {"action_type": "drop", "columns": ["revenue"]},
            "reason": "Dropping rows would discard at least ~28% of the data.",
        }
        cleaned = bool(on_review(translate_review(review), review))

    return {"analysis_runs": [{
        "run_id": f"r_{abs(hash(question)) % 99999}_{int(cleaned)}",
        "tool_name": "statistical_group_comparison", "status": "ok", "success": True,
        "arguments": {"target_col": "readmit_30d", "group_col": "clinic"},
        "metrics": {"method": "Welch t-test", "nobs": 200, "p_value": 0.0,
                    "significant_at_alpha": True, "top_group": "Clinic 7",
                    "lowest_group": "Clinic 3", "top_minus_lowest_mean_difference": 0.1,
                    "effect_size_name": "Hedges g", "effect_size": -1.0,
                    "effect_size_ci_low": -1.2, "effect_size_ci_high": -0.8},
        "metadata": {"cleaned": cleaned}}]}


def _df():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"clinic": rng.choice(["Clinic 7", "Clinic 3"], 100),
                         "readmit_30d": rng.integers(0, 2, 100)})


def run_mode_b_case(decision: bool):
    """Run one investigation with a scripted approve/reject; return (inv, prompts)."""
    prompts = []

    def on_review(prompt, review):
        prompts.append(prompt)
        return decision

    inv = investigate("How are the clinics doing?", _df(),
                      expand_fn=mock_clinic_expander, generate_fn=template_narrator,
                      run_fn=pausing_mock_run_fn, on_review=on_review)
    return inv, prompts


if __name__ == "__main__":
    inv_a, prompts_a = run_mode_b_case(True)
    inv_r, prompts_r = run_mode_b_case(False)

    # The wiring the carpet locks, deterministically:
    assert prompts_a and "drop rows" in prompts_a[0].lower() and "28%" in prompts_a[0]
    assert prompts_r and prompts_a[0] == prompts_r[0]   # same prompt, different decision
    assert inv_a.markdown and inv_r.markdown
    print(f"Mode B carpet example OK -- approve saw {len(prompts_a)} prompt(s), "
          f"reject saw {len(prompts_r)}; prompt: {prompts_a[0]!r}")
