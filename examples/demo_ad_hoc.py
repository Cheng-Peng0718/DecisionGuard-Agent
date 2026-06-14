"""
Demo: ad-hoc question against the weekly-clinic ledger.

Run:  python -m examples.demo_ad_hoc   (from the repo root)

It shows:
  * the verified narrative with numbers substituted from claims,
  * the causal gate catching the intentional 'readmissions climbed because ...'
    overreach and the pipeline dropping that segment (fail closed),
  * the provenance appendix.
"""

from decisionguard.backend.mock_statguard import weekly_clinic_ledger
from decisionguard.narrative.llm import mock_weekly_clinic
from decisionguard.narrative.pipeline import answer_ad_hoc_question


def main() -> None:
    ledger = weekly_clinic_ledger()
    question = "Why did Clinic 7 look off this week?"

    result = answer_ad_hoc_question(question, ledger, mock_weekly_clinic)

    print("=" * 70)
    print("GATE FINDINGS")
    print("=" * 70)
    if not result.findings:
        print("(none)")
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
