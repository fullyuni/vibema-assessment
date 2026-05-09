"""schema.py is the gatekeeper between an arbitrary DataSource and DuckDB.
A malformed extract must fail loudly *before* anything is written.

We probe two failure modes that exercise different pydantic paths: a
field-level constraint violation (units_sold must be >= 0) and a column
set mismatch (extra="forbid" guarding the schema's surface area).
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.config import Config
from src.pipeline import run_pipeline


class _StaticSource:
    """Minimal DataSource for handing pre-built (possibly bad) frames in."""

    def __init__(self, sales: pd.DataFrame, inventory: pd.DataFrame) -> None:
        self._sales = sales
        self._inventory = inventory

    def extract_sales(self) -> pd.DataFrame:
        return self._sales.copy()

    def extract_inventory(self) -> pd.DataFrame:
        return self._inventory.copy()


def _tmp_cfg(cfg: Config, tmp_path) -> Config:
    """Point duckdb_file at tmp; defensive in case validation lets us through."""
    test_cfg = cfg.model_copy(deep=True)
    test_cfg.paths.duckdb_file = str(tmp_path / "test.duckdb")
    return test_cfg


def test_validation_rejects_negative_units_sold(
    cfg: Config, sales: pd.DataFrame, inventory: pd.DataFrame, tmp_path
):
    sales.loc[0, "units_sold"] = -1
    with pytest.raises(ValueError, match="units_sold"):
        run_pipeline(_StaticSource(sales, inventory), _tmp_cfg(cfg, tmp_path))


def test_validation_rejects_unexpected_column(
    cfg: Config, sales: pd.DataFrame, inventory: pd.DataFrame, tmp_path
):
    sales["sneaky_extra"] = 1
    with pytest.raises(ValueError, match="sneaky_extra"):
        run_pipeline(_StaticSource(sales, inventory), _tmp_cfg(cfg, tmp_path))
