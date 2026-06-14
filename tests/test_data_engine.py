"""
Tests for the data layer (profiling) and the stand-in engine (intent -> claim).

These run fully offline; they build a small in-memory DuckDB table and assert the
engine returns well-formed claims with the metadata the gates depend on.
"""

import numpy as np
import pandas as pd
import pytest

from decisionguard.backend.engine import Intent, run as run_engine
from decisionguard.data.connection import DataConfig, get_engine
from decisionguard.data.profile import profile_table


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 400
    grp = rng.choice(["A", "B"], size=n)
    val = rng.normal(np.where(grp == "A", 10, 7), 2)
    flag = rng.choice(["yes", "no"], size=n, p=[0.3, 0.7])
    return pd.DataFrame({"grp": grp, "val": val, "flag": flag})


@pytest.fixture
def engine_with_table(df):
    eng = get_engine(DataConfig(backend="duckdb", path=":memory:"))
    df.to_sql("data", eng, index=False, if_exists="replace")
    return eng


def test_profile_classifies_columns(engine_with_table):
    prof = profile_table(engine_with_table, "data")
    roles = {c.name: c.role for c in prof.columns}
    assert roles["val"] == "numeric"
    assert roles["grp"] == "categorical"
    assert roles["flag"] == "categorical"
    assert prof.n_rows == 400


def test_estimate_claim_is_wellformed(df):
    c = run_engine(Intent(kind="estimate", metric="val"), df, claim_id="C1")
    assert c.kind == "point_estimate"
    assert c.ci is not None and c.ci[0] < c.value < c.ci[1]
    assert c.supports_causal is False
    assert c.subject  # non-empty, used by the narrator


def test_compare_claim_has_direction_and_pvalue(df):
    c = run_engine(
        Intent(kind="compare", metric="val", group="grp", group_a="A", group_b="B"),
        df, claim_id="C2",
    )
    assert c.kind == "comparison"
    assert c.direction in ("increase", "decrease", "no_change")
    assert c.p_value is not None
    assert c.supports_causal is False        # observational diff is never causal
    # Group A mean (~10) > group B mean (~7) -> positive difference, increase.
    assert c.direction == "increase"


def test_proportion_claim_in_percent(df):
    c = run_engine(
        Intent(kind="proportion", metric="flag", positive_value="yes"),
        df, claim_id="C3",
    )
    assert c.kind == "proportion"
    assert c.unit == "percent"
    assert 0.0 <= c.value <= 100.0
