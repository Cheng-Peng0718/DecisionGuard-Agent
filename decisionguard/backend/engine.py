"""
Stand-in analysis engine: Intent -> Claim, computed for real with scipy.

This plays the role the real StatGuard will play (route an analysis intent to a
validated computation and return a Claim). It is deliberately small -- three
intent kinds -- and every Claim it emits carries the metadata the gates need
(direction, ci, p_value, supports_causal=False, subject, provenance).

When real StatGuard is wired in (roadmap step B), this module is replaced; the
contract it must honour is exactly the signature `run(intent, df) -> Claim` and
the fully-populated Claim. Nothing downstream changes.

Boundary note: an observational comparison yields a DIFFERENCE, never a CAUSE, so
supports_causal is always False here. Only a claim from a genuine experiment
(randomised assignment) would set it True, and that decision belongs to the
engine that knows the design -- not to the narrative layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from ..claims.schema import Claim


@dataclass
class Intent:
    kind: str                       # estimate | compare | proportion
    metric: str                     # numeric column to summarise / compare
    group: Optional[str] = None     # categorical column (for compare)
    group_a: Optional[str] = None   # level of `group` (for compare)
    group_b: Optional[str] = None   # baseline level of `group` (for compare)
    positive_value: Optional[str] = None  # for proportion: the "success" level


def _ci_mean(series: pd.Series) -> tuple[float, float]:
    s = series.dropna()
    n = len(s)
    if n < 2:
        m = float(s.mean()) if n else 0.0
        return (m, m)
    se = float(s.std(ddof=1)) / np.sqrt(n)
    t = stats.t.ppf(0.975, df=n - 1)
    m = float(s.mean())
    return (m - t * se, m + t * se)


def _direction(delta: float, tol: float = 1e-9) -> str:
    if delta > tol:
        return "increase"
    if delta < -tol:
        return "decrease"
    return "no_change"


def run(intent: Intent, df: pd.DataFrame, *, claim_id: str) -> Claim:
    if intent.kind == "estimate":
        return _estimate(intent, df, claim_id)
    if intent.kind == "compare":
        return _compare(intent, df, claim_id)
    if intent.kind == "proportion":
        return _proportion(intent, df, claim_id)
    raise ValueError(f"unknown intent kind {intent.kind!r}")


def _estimate(intent: Intent, df: pd.DataFrame, claim_id: str) -> Claim:
    s = df[intent.metric].dropna()
    mean = float(s.mean())
    lo, hi = _ci_mean(s)
    metric_label = intent.metric.replace("_", " ")
    return Claim(
        claim_id=claim_id, kind="point_estimate", value=mean, unit="ratio",
        entity={"metric": intent.metric}, subject=f"the average {metric_label}",
        ci=(lo, hi), n=int(len(s)), supports_causal=False,
        source_plugin="estimate.mean",
        source_query=f"SELECT AVG({intent.metric}) FROM data",
    )


def _compare(intent: Intent, df: pd.DataFrame, claim_id: str) -> Claim:
    g = intent.group
    a = df.loc[df[g] == intent.group_a, intent.metric].dropna()
    b = df.loc[df[g] == intent.group_b, intent.metric].dropna()
    diff = float(a.mean() - b.mean())
    # Welch's t-test (unequal variances) for the difference in means.
    t_stat, p = stats.ttest_ind(a, b, equal_var=False)
    # CI for the difference (Welch).
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    dfree = se**4 / ((a.var(ddof=1) / len(a))**2 / (len(a) - 1)
                     + (b.var(ddof=1) / len(b))**2 / (len(b) - 1))
    tcrit = stats.t.ppf(0.975, df=dfree)
    metric_label = intent.metric.replace("_", " ")
    return Claim(
        claim_id=claim_id, kind="comparison", value=diff, unit="ratio",
        entity={"segment": str(intent.group_a), "metric": intent.metric},
        subject=f"the {metric_label} gap between {intent.group_a} and {intent.group_b}",
        direction=_direction(diff),
        ci=(float(diff - tcrit * se), float(diff + tcrit * se)),
        p_value=float(p), n=int(len(a) + len(b)), supports_causal=False,
        source_plugin="compare.welch_t",
        source_query=(f"Welch t-test of {intent.metric}: "
                      f"{intent.group_a} vs {intent.group_b}"),
    )


def _proportion(intent: Intent, df: pd.DataFrame, claim_id: str) -> Claim:
    s = df[intent.metric].dropna()
    hits = (s.astype(str) == str(intent.positive_value)).sum()
    n = len(s)
    p_hat = float(hits) / n if n else 0.0
    # Wilson-ish normal-approx CI (kept simple for the stand-in).
    se = np.sqrt(p_hat * (1 - p_hat) / n) if n else 0.0
    metric_label = intent.metric.replace("_", " ")
    return Claim(
        claim_id=claim_id, kind="proportion", value=p_hat * 100.0, unit="percent",
        entity={"metric": intent.metric},
        subject=f"the share of {metric_label} = {intent.positive_value}",
        ci=(max(0.0, (p_hat - 1.96 * se) * 100.0), min(100.0, (p_hat + 1.96 * se) * 100.0)),
        n=int(n), supports_causal=False,
        source_plugin="estimate.proportion",
        source_query=f"SELECT AVG({intent.metric}='{intent.positive_value}') FROM data",
    )
