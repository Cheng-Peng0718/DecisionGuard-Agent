"""
Live end-to-end demo: DecisionGuard drives the REAL StatGuard, then narrates.

    DG question + df
      -> StatGuard headless (supervisor + validated plugins)  [needs OPENAI_API_KEY]
      -> analysis_runs
      -> adapter maps to DG claims (blocked runs filtered)
      -> deterministic narrator + gates
      -> verified report

Prerequisites:
    1. StatGuard installed so `core` is importable:
         pip install -e /path/to/StatGuard-Agent
    2. OPENAI_API_KEY set (StatGuard's supervisor routes on a cheap model).

Run:
    python -m examples.demo_live_statguard

Narration here uses the deterministic template_narrator (no extra key) so this
isolates the StatGuard integration. Swap in the GPT-5.5 backend for real prose.
"""

import os

import numpy as np
import pandas as pd

from decisionguard.backend.statguard_adapter import run_statguard, claims_from_runs
from decisionguard.claims.ledger import ClaimsLedger
from decisionguard.narrative.pipeline import answer_ad_hoc_question
from decisionguard.narrative.template_narrator import template_narrator


def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass
    if not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY first (StatGuard's supervisor needs it).")
        return

    rng = np.random.default_rng(20260611)
    df = pd.DataFrame({
        "readmit_30d": np.concatenate([
            rng.normal(0.142, 0.05, 200),
            rng.normal(0.091, 0.05, 200),
        ]),
        "clinic": ["Clinic 7"] * 200 + ["Clinic 3"] * 200,
    })
    question = ("Is the 30-day readmission rate different between Clinic 7 and "
                "Clinic 3, and how large is the difference?")

    print("Driving StatGuard headless (this makes real LLM routing calls)...")
    result = run_statguard(question, df, on_human_review="approve")
    runs = result.get("analysis_runs", [])
    print(f"  StatGuard status: {result.get('status')}, analysis_runs: {len(runs)}")

    claims = claims_from_runs(runs)
    print(f"  mapped to {len(claims)} DG claim(s) (blocked/failed runs filtered)\n")

    ledger = ClaimsLedger(claims)
    report = answer_ad_hoc_question(question, ledger, template_narrator)

    print("=" * 64)
    print("DECISIONGUARD VERIFIED REPORT (from real StatGuard output)")
    print("=" * 64)
    print(report.markdown)

    if report.findings:
        print("\ngate findings:")
        for f in report.findings:
            print(f"  [{f.severity}] {f.gate}: {f.message}")


if __name__ == "__main__":
    main()
