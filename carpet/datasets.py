"""Datasets for the DecisionGuard end-to-end (Layer 2) carpet.

Three deliberately different shapes so the sweep exercises generality, not just
the demo's happy path:

  * clinic_2group   -- the baseline 2-group healthcare set (what the demo uses)
  * clinic_multigroup -- FOUR clinics, to expose the multi-group gap (the mapper
                         currently keeps only the top/lowest extremes, and a
                         narrator that names a middle clinic risks a gate drop)
  * store_sales     -- a NON-healthcare schema with different column names and
                       units (USD revenue, a 0/1 returned flag, a 1-10 score),
                       to check the mapper/narrator are not fitted to the demo

Each builder returns a pandas DataFrame with a fixed seed for reproducibility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def clinic_2group(seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 600
    clinic = rng.choice(["Clinic 7", "Clinic 3"], size=n, p=[0.5, 0.5])
    base_wait = np.where(clinic == "Clinic 7", 42.0, 33.0)
    wait = np.clip(rng.normal(base_wait, 9.0), 3, None).round(1)
    base_sat = np.where(clinic == "Clinic 7", 4.1, 4.5)
    satisfaction = np.clip(rng.normal(base_sat, 0.5), 1, 5).round(2)
    p_readmit = np.where(clinic == "Clinic 7", 0.16, 0.10)
    readmit = (rng.random(n) < p_readmit).astype(int)
    return pd.DataFrame({
        "clinic": clinic,
        "wait_minutes": wait,
        "satisfaction": satisfaction,
        "readmit_30d": readmit,
    })


def clinic_multigroup(seed: int = 13) -> pd.DataFrame:
    """Four clinics with a clear gradient -- the middle two are the trap."""
    rng = np.random.default_rng(seed)
    n = 800
    clinics = ["Clinic 2", "Clinic 4", "Clinic 5", "Clinic 9"]
    clinic = rng.choice(clinics, size=n)
    wait_by = {"Clinic 2": 30.0, "Clinic 4": 36.0, "Clinic 5": 41.0, "Clinic 9": 48.0}
    sat_by = {"Clinic 2": 4.6, "Clinic 4": 4.4, "Clinic 5": 4.2, "Clinic 9": 3.9}
    rd_by = {"Clinic 2": 0.08, "Clinic 4": 0.11, "Clinic 5": 0.14, "Clinic 9": 0.18}
    wait = np.clip(rng.normal([wait_by[c] for c in clinic], 8.0), 3, None).round(1)
    satisfaction = np.clip(rng.normal([sat_by[c] for c in clinic], 0.5), 1, 5).round(2)
    readmit = (rng.random(n) < np.array([rd_by[c] for c in clinic])).astype(int)
    return pd.DataFrame({
        "clinic": clinic,
        "wait_minutes": wait,
        "satisfaction": satisfaction,
        "readmit_30d": readmit,
    })


def store_sales(seed: int = 17) -> pd.DataFrame:
    """A different domain entirely: stores, channels, USD revenue, returns."""
    rng = np.random.default_rng(seed)
    n = 700
    region = rng.choice(["North", "South", "West"], size=n)
    channel = rng.choice(["online", "in_store"], size=n, p=[0.55, 0.45])
    base_rev = np.where(channel == "online", 120.0, 95.0) + \
        np.select([region == "North", region == "South", region == "West"],
                  [25.0, 0.0, 12.0])
    revenue = np.clip(rng.normal(base_rev, 30.0), 5, None).round(2)
    csat = np.clip(rng.normal(np.where(channel == "online", 7.8, 8.3), 1.2), 1, 10).round(1)
    p_return = np.where(channel == "online", 0.18, 0.09)
    returned = (rng.random(n) < p_return).astype(int)
    return pd.DataFrame({
        "region": region,
        "channel": channel,
        "revenue_usd": revenue,
        "csat_score": csat,
        "returned": returned,
    })


BUILDERS = {
    "clinic_2group": clinic_2group,
    "clinic_multigroup": clinic_multigroup,
    "store_sales": store_sales,
}


def build(name: str) -> pd.DataFrame:
    if name not in BUILDERS:
        raise KeyError(f"unknown dataset {name!r}; have {list(BUILDERS)}")
    return BUILDERS[name]()
