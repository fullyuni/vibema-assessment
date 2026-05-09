"""Source-faithful row schemas for the assessment's two raw outputs.

These match the assessment's required schemas exactly. The pipeline validates
every row of incoming DataFrames against these models before normalizing into
the unified analytical schema.
"""
from __future__ import annotations

from datetime import date

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class StoreSalesRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    store_id: str
    sku_id: str
    category: str
    date: date
    units_sold: int = Field(ge=0)
    revenue: float = Field(ge=0.0)
    promotional_flag: bool
    discount_pct: int = Field(ge=0, le=100)


class WarehouseInventoryRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    warehouse_id: str
    sku_id: str
    date: date
    units_on_hand: int = Field(ge=0)
    units_received: int = Field(ge=0)
    supplier_lead_time_days: int = Field(ge=1)
    reorder_point: int = Field(ge=0)
    stockout_flag: bool


def _validate_rows(df: pd.DataFrame, model: type[BaseModel], label: str) -> None:
    if df.empty:
        raise ValueError(f"{label} DataFrame is empty")
    expected = set(model.model_fields.keys())
    actual = set(df.columns)
    if expected != actual:
        missing = expected - actual
        extra = actual - expected
        raise ValueError(
            f"{label} columns mismatch. missing={sorted(missing)} extra={sorted(extra)}"
        )
    try:
        for record in df.to_dict(orient="records"):
            model.model_validate(record)
    except ValidationError as e:
        raise ValueError(f"{label} row validation failed: {e}") from e


def validate_store_sales(df: pd.DataFrame) -> None:
    _validate_rows(df, StoreSalesRow, "store_sales")


def validate_warehouse_inventory(df: pd.DataFrame) -> None:
    _validate_rows(df, WarehouseInventoryRow, "warehouse_inventory")
