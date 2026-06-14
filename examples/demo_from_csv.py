"""
End-to-end demo from a real CSV (no API key required).

    python -m examples.demo_from_csv

Flow:
  load CSV -> DuckDB  ->  profile (data dictionary)
  -> run a few analysis intents through the stand-in engine (real scipy)
  -> claims ledger
  -> deterministic template narrator (zero LLM)
  -> the SAME anti-fabrication gates
  -> rendered verified report

The intents here are HARDCODED. Turning a free-text question into this intent
list is the job of the LLM planner -- the next increment. Everything from the
intents onward is what you see working below.
"""

from decisionguard.backend.engine import Intent, run as run_engine
from decisionguard.claims.ledger import ClaimsLedger
from decisionguard.data.connection import DataConfig, get_engine
from decisionguard.data.profile import load_csv, profile_table
from decisionguard.narrative.pipeline import answer_ad_hoc_question
from decisionguard.narrative.template_narrator import template_narrator

CSV = "examples/data/clinic_week.csv"


def main() -> None:
    engine = get_engine(DataConfig(backend="duckdb", path=":memory:"))
    load_csv(engine, CSV, table="data")
    profile = profile_table(engine, "data")

    print("=" * 70)
    print("DATA DICTIONARY (what the planner LLM would see)")
    print("=" * 70)
    print(profile.dictionary_text())

    import pandas as pd
    from sqlalchemy import text
    df = pd.read_sql(text("SELECT * FROM data"), engine)

    # Hardcoded intents (the planner LLM will produce these from a question).
    intents = [
        Intent(kind="proportion", metric="readmit_30d", positive_value="1"),
        Intent(kind="compare", metric="readmit_30d", group="clinic",
               group_a="Clinic 7", group_b="Clinic 3"),
        Intent(kind="estimate", metric="wait_minutes"),
        Intent(kind="estimate", metric="satisfaction"),
    ]
    ledger = ClaimsLedger(
        run_engine(it, df, claim_id=f"C{i+1}") for i, it in enumerate(intents)
    )

    question = "How did the clinics perform on readmissions this week?"
    result = answer_ad_hoc_question(question, ledger, template_narrator)

    print()
    print("=" * 70)
    print("GATE FINDINGS")
    print("=" * 70)
    print("(clean)" if not result.findings else "")
    for f in result.findings:
        print(f"  [{f.severity:6}] {f.gate:20} seg#{f.segment_index}: {f.message}")

    print()
    print("=" * 70)
    print("VERIFIED REPORT")
    print("=" * 70)
    print(result.markdown)


if __name__ == "__main__":
    main()
