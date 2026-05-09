"""Shared fixtures. Generation runs once per session; tests get fresh copies."""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pytest

from src.config import Config, load_config
from src.datasource import SyntheticDataSource
from src.forecast import SKUResult, fit_and_forecast_sku, load_sku_panel
from src.pipeline import run_pipeline


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config("config/default.yaml")


@pytest.fixture(scope="session")
def datasource(cfg: Config) -> SyntheticDataSource:
    return SyntheticDataSource(cfg)


@pytest.fixture
def sales(datasource: SyntheticDataSource):
    return datasource.extract_sales()


@pytest.fixture
def inventory(datasource: SyntheticDataSource):
    return datasource.extract_inventory()


@pytest.fixture(scope="session")
def loaded_db(
    cfg: Config,
    datasource: SyntheticDataSource,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Run the pipeline once into a tmp DuckDB and hand back the path.

    Session-scoped so the ETL pays its cost once across the suite.
    """
    tmp_db = tmp_path_factory.mktemp("duckdb") / "test.duckdb"
    test_cfg = cfg.model_copy(deep=True)
    test_cfg.paths.duckdb_file = str(tmp_db)
    run_pipeline(datasource, test_cfg)
    return tmp_db


@pytest.fixture(scope="session")
def forecast_results(loaded_db: Path, cfg: Config) -> list[SKUResult]:
    """Per-SKU bootstrap forecasts, run once per session.

    Uses n_boot=50 (vs production 500) — enough for non-degenerate
    spread on every property we assert without paying the full cost.
    """
    con = duckdb.connect(str(loaded_db), read_only=True)
    try:
        sku_ids = sorted(
            con.execute("SELECT DISTINCT sku_id FROM fact_sales").df()["sku_id"]
        )
        panel = load_sku_panel(con, cfg.carryover.decay)
    finally:
        con.close()

    rng = np.random.default_rng(cfg.seed)
    results: list[SKUResult] = []
    for sku in sku_ids:
        r = fit_and_forecast_sku(panel, sku, n_boot=50, rng=rng)
        if r is not None:
            results.append(r)
    return results
