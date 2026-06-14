"""
Live demo of the FULL DecisionGuard loop.

    user question + df
      -> GPT-5.5 expands into N focused questions   [needs OPENAI_API_KEY]
      -> each runs through real StatGuard            [needs StatGuard installed]
      -> verified runs aggregated into DG claims
      -> report (deterministic narrator here; swap in GPT-5.5 for prose)

Run:
    python -m examples.demo_investigate_live

This validates the new piece -- the GPT-5.5 expander -- plus multi-question
aggregation. Narration uses the template narrator to isolate the expansion; to
get GPT-5.5 prose, pass make_openai_generate_fn() as generate_fn below.
"""

import os

import numpy as np
import pandas as pd

from decisionguard.backend.statguard_adapter import run_statguard
from decisionguard.expansion.openai_backend import make_openai_expand_fn
from decisionguard.investigate import investigate
from decisionguard.narrative.template_narrator import template_narrator
# from decisionguard.narrative.openai_backend import make_openai_generate_fn


def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass
    if not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY first.")
        return

    rng = np.random.default_rng(20260611)
    n = 600
    clinic = rng.choice(["Clinic 7", "Clinic 3"], size=n)
    df = pd.DataFrame({
        "clinic": clinic,
        "readmit_30d": (rng.random(n) < np.where(clinic == "Clinic 7", 0.142, 0.091)).astype(int),
        "wait_minutes": rng.normal(np.where(clinic == "Clinic 7", 41, 33), 9).clip(5).round(1),
        "satisfaction": rng.normal(np.where(clinic == "Clinic 7", 4.1, 4.5), 0.5).clip(1, 5).round(2),
    })

    question = "How are the clinics performing on readmissions, and what's driving any differences?"

    print("Expanding the question with GPT-5.5...")
    inv = investigate(
        question, df,
        expand_fn=make_openai_expand_fn(),       # GPT-5.5 planner
        generate_fn=template_narrator,           # swap make_openai_generate_fn() for prose
        run_fn=run_statguard,
    )

    print(f"\nIntent: {inv.plan.intent_summary}\n")
    print(f"GPT-5.5 expanded into {len(inv.plan)} focused question(s):")
    for q in inv.plan:
        print(f"  [{q.expected_analysis or '?'}] {q.question}")
        if q.rationale:
            print(f"      -> {q.rationale}")

    print(f"\nStatGuard runs aggregated: {inv.n_runs}  ->  DG claims: {inv.n_claims}")
    print("=" * 64)
    print("DECISIONGUARD INVESTIGATION REPORT")
    print("=" * 64)
    print(inv.markdown)

    if inv.findings:
        print("\ngate findings:")
        for f in inv.findings:
            print(f"  [{f.severity}] {f.gate}: {f.message}")


if __name__ == "__main__":
    main()
