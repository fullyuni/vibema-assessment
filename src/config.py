"""Config loading and validation. Single source of truth for tunable parameters."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class DateRange(BaseModel):
    start: date
    days: int = Field(gt=0)


class SKUs(BaseModel):
    count: int = Field(ge=1)
    categories: int = Field(ge=1)
    baseline_range: tuple[float, float]
    trend_range: tuple[float, float]
    price_range: tuple[float, float]


class Stores(BaseModel):
    count: int = Field(ge=1)


class Warehouses(BaseModel):
    count: int = Field(ge=1)
    store_to_warehouse: list[int]


class Categories(BaseModel):
    promo_lift_range: tuple[float, float]


class WeeklySeasonality(BaseModel):
    values: list[float]

    @field_validator("values")
    @classmethod
    def _seven(cls, v: list[float]) -> list[float]:
        if len(v) != 7:
            raise ValueError("weekly_seasonality.values must have length 7 (Mon..Sun)")
        return v


class Promo(BaseModel):
    daily_probability: float = Field(ge=0.0, le=1.0)
    min_gap_days: int = Field(ge=1)
    duration_range: tuple[int, int]
    discount_options: list[int]


class Carryover(BaseModel):
    decay: float = Field(ge=0.0, lt=1.0)


class Noise(BaseModel):
    log_sigma: float = Field(gt=0.0)


class Inventory(BaseModel):
    initial_stock_days: int = Field(ge=1)
    reorder_point_days: int = Field(ge=1)
    reorder_target_days: int = Field(ge=1)
    lead_time_range: tuple[int, int]


class Paths(BaseModel):
    data_dir: str
    outputs_dir: str
    generator_params_file: str
    duckdb_file: str


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int
    date_range: DateRange
    skus: SKUs
    stores: Stores
    warehouses: Warehouses
    categories: Categories
    weekly_seasonality: WeeklySeasonality
    promo: Promo
    carryover: Carryover
    noise: Noise
    inventory: Inventory
    paths: Paths

    def cross_validate(self) -> None:
        if len(self.warehouses.store_to_warehouse) != self.stores.count:
            raise ValueError(
                f"warehouses.store_to_warehouse must have one entry per store "
                f"({self.stores.count}), got {len(self.warehouses.store_to_warehouse)}"
            )
        if max(self.warehouses.store_to_warehouse) >= self.warehouses.count:
            raise ValueError(
                "warehouses.store_to_warehouse references a warehouse beyond warehouses.count"
            )
        if min(self.warehouses.store_to_warehouse) < 0:
            raise ValueError("warehouses.store_to_warehouse contains a negative index")
        if self.skus.count < self.skus.categories:
            raise ValueError("skus.count must be >= skus.categories")
        if self.inventory.reorder_point_days >= self.inventory.reorder_target_days:
            raise ValueError("inventory.reorder_point_days must be < reorder_target_days")


def load_config(path: str | Path = "config/default.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    cfg = Config.model_validate(raw)
    cfg.cross_validate()
    return cfg
