"""
Live demo: ad-hoc question answered by GPT-5.5, then run through the gates.

Requires:
    pip install openai
    set OPENAI_API_KEY=...        (Windows PowerShell: $env:OPENAI_API_KEY="...")

Run from the repo root:
    python -m examples.demo_ad_hoc_live

The model produces a structured draft; the SAME deterministic gates that the
offline demo uses then validate it. Any literal number, dangling reference, or
unsupported causal-in-fact the model emits gets caught and the segment is dropped
(fail closed) before rendering.

Flip reveal_values=False below to run the stronger 'the model never sees a
number' variant.
"""

import os
import sys

from decisionguard.backend.mock_statguard import weekly_clinic_ledger
from decisionguard.narrative.openai_backend import make_openai_generate_fn
from decisionguard.narrative.pipeline import answer_ad_hoc_question


def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("set OPENAI_API_KEY first (PowerShell: $env:OPENAI_API_KEY=\"...\")")

    ledger = weekly_clinic_ledger()
    question = "Why did Clinic 7 look off this week, and what should we look at?"

    generate_fn = make_openai_generate_fn(
        model="gpt-5.5",
        reasoning_effort="medium",
        reveal_values=True,     # set False for the 'model never sees a number' variant
    )

    result = answer_ad_hoc_question(question, ledger, generate_fn)

    print("=" * 70)
    print("GATE FINDINGS (on the model's own output)")
    print("=" * 70)
    if not result.findings:
        print("(clean)")
    for f in result.findings:
        print(f"  [{f.severity:6}] {f.gate:20} seg#{f.segment_index}: {f.message}")
    if result.dropped_segments:
        print(f"\n  dropped segments (failed closed): {result.dropped_segments}")

    print()
    print("=" * 70)
    print("RENDERED NARRATIVE")
    print("=" * 70)
    print(result.markdown)


if __name__ == "__main__":
    main()
