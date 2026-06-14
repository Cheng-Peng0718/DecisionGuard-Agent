"""
Mock StatGuard backend.

Stands in for the real StatGuard engine so DecisionGuard can be built and tested
before the in-process integration is wired up. It produces a small, realistic
ClaimsLedger from a healthcare-flavoured weekly-clinic scenario (ChenMed-shaped).

When the real StatGuard is integrated, this module is the only thing that gets
replaced: everything downstream consumes a ClaimsLedger and does not care where
the claims came from. The crucial contract the real engine must honour is that
every Claim carries direction / supports_causal / ci / provenance.
"""

from __future__ import annotations

from ..claims.ledger import ClaimsLedger
from ..claims.schema import Claim


def weekly_clinic_ledger() -> ClaimsLedger:
    """A canned ledger for the ad-hoc demo: 'Why did Clinic 7 look off this week?'"""
    return ClaimsLedger([
        Claim(
            claim_id="C1",
            kind="point_estimate",
            value=14.2,
            unit="percent",
            entity={"clinic": "Clinic 7", "metric": "readmission_rate"},
            subject="Clinic 7's 30-day readmission rate",
            period="2026-W23",
            vs_period="2026-W19:W22",
            direction="increase",
            ci=(11.8, 16.6),
            n=412,
            supports_causal=False,
            source_plugin="run_proportion_estimate",
            source_query="SELECT AVG(readmit_30d) FROM visits WHERE clinic='C7' AND week=2026-23",
        ),
        Claim(
            claim_id="C2",
            kind="point_estimate",
            value=9.8,
            unit="percent",
            entity={"clinic": "Network", "metric": "readmission_rate"},
            subject="the network 30-day readmission rate",
            period="2026-W23",
            direction="no_change",
            ci=(9.1, 10.5),
            n=6840,
            supports_causal=False,
            source_plugin="run_proportion_estimate",
            source_query="SELECT AVG(readmit_30d) FROM visits WHERE week=2026-23",
        ),
        Claim(
            claim_id="C3",
            kind="comparison",
            value=4.4,
            unit="percent",
            entity={"clinic": "Clinic 7", "metric": "readmission_rate vs network"},
            subject="Clinic 7's readmission gap versus the network",
            period="2026-W23",
            direction="increase",
            p_value=0.03,
            ci=(0.5, 8.3),
            n=412,
            supports_causal=False,   # a significant DIFFERENCE, not a cause
            source_plugin="run_group_comparison",
            source_query="two-proportion z-test: C7 vs network, week 2026-23",
        ),
        Claim(
            claim_id="C4",
            kind="point_estimate",
            value=4.1,
            unit="score",
            entity={"clinic": "Clinic 7", "metric": "patient_satisfaction"},
            subject="Clinic 7's patient satisfaction score",
            period="2026-W23",
            vs_period="2026-W19:W22",
            direction="decrease",
            ci=(3.9, 4.3),
            n=98,
            supports_causal=False,
            source_plugin="run_point_estimate",
            source_query="SELECT AVG(csat) FROM surveys WHERE clinic='C7' AND week=2026-23",
        ),
    ])
