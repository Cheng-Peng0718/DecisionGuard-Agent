"""
Data connection.

A single SQLAlchemy engine factory. Today it builds a DuckDB engine; switching to
Snowflake or Postgres later is a change to this one function plus a connection
string, not a change to any analysis code. All data access in the project goes
through the engine returned here, so the migration surface stays tiny.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import Engine, create_engine


@dataclass
class DataConfig:
    backend: str = "duckdb"     # duckdb | snowflake | postgres
    path: str = ":memory:"      # duckdb file path (or :memory:)
    url: str = ""               # full SQLAlchemy URL for snowflake/postgres


def get_engine(config: DataConfig) -> Engine:
    if config.backend == "duckdb":
        return create_engine(f"duckdb:///{config.path}")
    if config.backend in ("snowflake", "postgres"):
        if not config.url:
            raise ValueError(f"{config.backend} backend requires config.url")
        return create_engine(config.url)
    raise ValueError(f"unknown backend {config.backend!r}")
