"""Phase 2 ETL: DataSource -> validate -> star schema -> DuckDB -> analytics.

The pipeline depends only on the DataSource protocol for row-level data and
on Config for operational metadata (the store->warehouse mapping, output
paths). Swapping in a real source means writing a new DataSource
implementation with no changes here.

Schema: two fact tables sharing four conformed dimensions. Sales and
inventory live at different grains (store-day vs warehouse-day); merging
them into a single table would force an arbitrary aggregation. They join
in SQL via dim_store.assigned_warehouse_id when a query needs to bridge
the grains.
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pandas as pd

from src import schema
from src.config import Config, load_config
from src.datasource import DataSource, ParquetDataSource


# Source of truth for which views the SQL file produces and how to label
# them when printing results. Order matches sql/analytics.sql.
QUERY_CATALOG: list[tuple[str, str]] = [
    ("v_sell_through_by_sku_day", "Daily sell-through rate by SKU"),
    ("v_days_of_inventory", "Days of inventory remaining (warehouse, SKU)"),
    ("v_stockout_frequency_by_category", "Stockout frequency by category"),
    ("v_promo_revenue_impact", "Revenue impact of promotional periods (naive)"),
]


def build_dim_sku(sales: pd.DataFrame) -> pd.DataFrame:
    out = (
        sales[["sku_id", "category"]]
        .drop_duplicates()
        .sort_values("sku_id")
        .reset_index(drop=True)
    )
    if out["sku_id"].duplicated().any():
        raise ValueError("dim_sku: a sku_id maps to more than one category")
    return out


def build_dim_date(sales: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
    dates = sorted(set(sales["date"]).union(set(inventory["date"])))
    ts = pd.DatetimeIndex(pd.to_datetime(dates))
    return pd.DataFrame(
        {
            "date": list(dates),
            "day_of_week": ts.dayofweek,
            "week_of_year": ts.isocalendar().week.astype("int64").to_numpy(),
            "month": ts.month,
            "is_weekend": ts.dayofweek >= 5,
        }
    )


def build_dim_store(sales: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Store dim with assigned_warehouse_id from config.

    The DataSource protocol carries row-level data only; the mapping is
    operational metadata sourced from Config. We cross-check that the
    config covers exactly the store_ids appearing in sales — a real
    source whose master data drifted from the config would fail loudly
    here.
    """
    observed = sorted(sales["store_id"].unique())
    expected = [f"S{i + 1:02d}" for i in range(cfg.stores.count)]
    if observed != expected:
        raise ValueError(
            f"dim_store: store_ids in sales ({observed}) do not match "
            f"config-derived expectation ({expected})"
        )
    return pd.DataFrame(
        {
            "store_id": expected,
            "assigned_warehouse_id": [
                f"W{cfg.warehouses.store_to_warehouse[i] + 1:02d}"
                for i in range(cfg.stores.count)
            ],
        }
    )


def build_dim_warehouse(inventory: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"warehouse_id": sorted(inventory["warehouse_id"].unique())}
    )


def build_fact_sales(sales: pd.DataFrame) -> pd.DataFrame:
    # category is a dim attribute, drop from the fact.
    return sales.drop(columns=["category"]).reset_index(drop=True)


def build_fact_inventory(inventory: pd.DataFrame) -> pd.DataFrame:
    return inventory.reset_index(drop=True)


def _load_table(
    con: duckdb.DuckDBPyConnection,
    name: str,
    df: pd.DataFrame,
    date_cols: tuple[str, ...] = (),
) -> None:
    """Register the frame, then materialize a typed table.

    We cast date columns explicitly to DATE so dim_date.date and the
    fact tables share a clean type — without the cast, pandas object
    columns of python date objects can come through as VARCHAR.
    """
    tmp = f"_tmp_{name}"
    df_for_duck = df.copy()
    for c in date_cols:
        df_for_duck[c] = pd.to_datetime(df_for_duck[c])
    con.register(tmp, df_for_duck)
    select_cols = [
        f"CAST({c} AS DATE) AS {c}" if c in date_cols else c
        for c in df.columns
    ]
    con.execute(
        f"CREATE OR REPLACE TABLE {name} AS "
        f"SELECT {', '.join(select_cols)} FROM {tmp}"
    )
    con.unregister(tmp)


def _execute_sql_file(con: duckdb.DuckDBPyConnection, path: Path) -> None:
    """Execute a multi-statement SQL file by splitting on semicolons.

    Line comments are stripped first so a stray ';' inside a comment can't
    break the split. Our analytics SQL has no embedded semicolons inside
    string literals, so simple splitting is sufficient.
    """
    raw = path.read_text()
    code_only = "\n".join(
        line for line in raw.splitlines() if not line.lstrip().startswith("--")
    )
    for stmt in (s.strip() for s in code_only.split(";")):
        if stmt:
            con.execute(stmt)


def run_pipeline(
    source: DataSource,
    cfg: Config,
    sql_path: str | Path = "sql/analytics.sql",
) -> dict[str, pd.DataFrame]:
    sales_raw = source.extract_sales()
    inventory_raw = source.extract_inventory()

    schema.validate_store_sales(sales_raw)
    schema.validate_warehouse_inventory(inventory_raw)

    tables = {
        "dim_sku": (build_dim_sku(sales_raw), ()),
        "dim_date": (build_dim_date(sales_raw, inventory_raw), ("date",)),
        "dim_store": (build_dim_store(sales_raw, cfg), ()),
        "dim_warehouse": (build_dim_warehouse(inventory_raw), ()),
        "fact_sales": (build_fact_sales(sales_raw), ("date",)),
        "fact_inventory": (build_fact_inventory(inventory_raw), ("date",)),
    }

    db_path = Path(cfg.paths.duckdb_file)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)

    con = duckdb.connect(str(db_path))
    try:
        for name, (df, date_cols) in tables.items():
            _load_table(con, name, df, date_cols)

        _execute_sql_file(con, Path(sql_path))

        results: dict[str, pd.DataFrame] = {}
        for view_name, _title in QUERY_CATALOG:
            results[view_name] = con.execute(
                f"SELECT * FROM {view_name}"
            ).df()
    finally:
        con.close()

    return results


def main(config_path: str = "config/default.yaml") -> int:
    cfg = load_config(config_path)
    data_dir = Path(cfg.paths.data_dir)
    if not (data_dir / "store_sales.parquet").exists():
        print(
            f"error: {data_dir}/store_sales.parquet not found. "
            f"Run `make generate` first.",
            file=sys.stderr,
        )
        return 2

    source = ParquetDataSource(data_dir)
    results = run_pipeline(source, cfg)

    print(f"loaded DuckDB at {cfg.paths.duckdb_file}\n")
    for view_name, title in QUERY_CATALOG:
        df = results[view_name]
        print(f"=== {title}  [{view_name}, {len(df)} rows] ===")
        print(df.head(10).to_string(index=False))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
