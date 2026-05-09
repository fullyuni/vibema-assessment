"""End-to-end pipeline assertions on the materialized DuckDB.

Row counts pin down ETL completeness: any silently-dropped or
duplicated row would shift the count off the configured cardinality.
Type checks pin down the date-cast path — a regression to VARCHAR
would still load but break date arithmetic in the analytics SQL.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from src.config import Config


@pytest.fixture(scope="session")
def db_con(loaded_db: Path):
    con = duckdb.connect(str(loaded_db), read_only=True)
    yield con
    con.close()


def test_loaded_tables_match_configured_cardinality(
    db_con: duckdb.DuckDBPyConnection, cfg: Config
):
    n_days = cfg.date_range.days
    expected = {
        "dim_sku": cfg.skus.count,
        "dim_date": n_days,
        "dim_store": cfg.stores.count,
        "dim_warehouse": cfg.warehouses.count,
        "fact_sales": cfg.skus.count * cfg.stores.count * n_days,
        "fact_inventory": cfg.skus.count * cfg.warehouses.count * n_days,
    }
    for table, n in expected.items():
        actual = db_con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        assert actual == n, f"{table}: expected {n} rows, got {actual}"


def test_date_columns_loaded_as_DATE_type(db_con: duckdb.DuckDBPyConnection):
    for table in ("fact_sales", "fact_inventory", "dim_date"):
        cols = db_con.execute(f"DESCRIBE {table}").df()
        date_row = cols[cols["column_name"] == "date"]
        assert len(date_row) == 1, f"{table}: no 'date' column found"
        ctype = date_row.iloc[0]["column_type"]
        assert ctype == "DATE", f"{table}.date is {ctype}, expected DATE"
