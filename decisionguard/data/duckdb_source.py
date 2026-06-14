"""
Read-only DuckDB source.

The lightweight path for "DecisionGuard over DuckDB": pull a table out of a
DuckDB file into a DataFrame, then hand that DataFrame to the existing pipeline
(StatGuard analyses it exactly as if it had been uploaded). DecisionGuard never
writes SQL here -- it does a single read-only SELECT to materialise a table.

This module is deliberately tiny and dependency-light. It is the seed of the
shared data layer ("dataspine") that DG, SG, and any future SQL agent will
import once the data-prep epic extracts it; the table-load / list-tables surface
is meant to survive that move unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import duckdb
import pandas as pd

# Bundled demo database (e-commerce: customers, orders, products, ...). Resolved
# from the package so `streamlit run app.py` finds it regardless of cwd.
DEMO_DB: Path = Path(__file__).resolve().parents[1] / "demo_data" / "ecommerce_demo.duckdb"


def list_tables(db_path) -> List[str]:
    """Table names in a DuckDB file (read-only)."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    finally:
        con.close()


def load_table(db_path, table: str, limit: Optional[int] = None) -> pd.DataFrame:
    """Materialise one table as a DataFrame (read-only SELECT *).

    `table` is validated against the live table list before being interpolated,
    so there is no injection surface even though the name is quoted into SQL.
    """
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        names = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if table not in names:
            raise ValueError(f"unknown table {table!r}; available: {sorted(names)}")
        query = f'SELECT * FROM "{table}"'
        if limit:
            query += f" LIMIT {int(limit)}"
        return con.execute(query).df()
    finally:
        con.close()
