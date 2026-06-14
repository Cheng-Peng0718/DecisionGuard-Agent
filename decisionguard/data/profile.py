"""
Load a CSV into DuckDB and profile it into a 'data dictionary'.

The data dictionary is the deterministic, LLM-free description of what columns
exist and what shape they have. It is what the (future) planner LLM reads to
decide which analyses to request -- the planner never sees raw rows, only this
profile, which keeps row-level data out of the prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from sqlalchemy import Engine, text


@dataclass
class ColumnProfile:
    name: str
    role: str                       # numeric | categorical | datetime
    n_null: int
    n_unique: int
    # numeric only:
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    # categorical only:
    top_values: list[str] = field(default_factory=list)


@dataclass
class TableProfile:
    table: str
    n_rows: int
    columns: list[ColumnProfile]

    def dictionary_text(self) -> str:
        """Compact, model-readable description used by the planner."""
        lines = [f"table `{self.table}` ({self.n_rows} rows)"]
        for c in self.columns:
            if c.role == "numeric":
                detail = f"min={c.minimum:g}, max={c.maximum:g}, mean={c.mean:g}"
            elif c.role == "categorical":
                detail = f"{c.n_unique} categories e.g. {', '.join(c.top_values[:5])}"
            else:
                detail = f"{c.n_unique} distinct"
            lines.append(f"  - {c.name} [{c.role}] nulls={c.n_null}; {detail}")
        return "\n".join(lines)


def load_csv(engine: Engine, csv_path: str, table: str) -> None:
    """Load a CSV into DuckDB as `table` using DuckDB's native reader."""
    safe = csv_path.replace("'", "''")
    with engine.begin() as conn:
        conn.execute(text(f"CREATE OR REPLACE TABLE {table} AS "
                          f"SELECT * FROM read_csv_auto('{safe}')"))


def profile_table(engine: Engine, table: str, *, top_k: int = 8) -> TableProfile:
    df = pd.read_sql(text(f"SELECT * FROM {table}"), engine)
    cols: list[ColumnProfile] = []
    for name in df.columns:
        s = df[name]
        n_null = int(s.isna().sum())
        n_unique = int(s.nunique(dropna=True))
        if pd.api.types.is_numeric_dtype(s):
            cols.append(ColumnProfile(
                name=name, role="numeric", n_null=n_null, n_unique=n_unique,
                minimum=float(s.min()) if n_unique else None,
                maximum=float(s.max()) if n_unique else None,
                mean=float(s.mean()) if n_unique else None,
            ))
        elif pd.api.types.is_datetime64_any_dtype(s):
            cols.append(ColumnProfile(
                name=name, role="datetime", n_null=n_null, n_unique=n_unique))
        else:
            top = [str(v) for v in s.value_counts().head(top_k).index.tolist()]
            cols.append(ColumnProfile(
                name=name, role="categorical", n_null=n_null, n_unique=n_unique,
                top_values=top))
    return TableProfile(table=table, n_rows=len(df), columns=cols)
