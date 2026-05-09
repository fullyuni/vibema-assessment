"""DataSource protocol + synthetic implementation.

The pipeline depends only on the protocol — a real source (DB connector, API
client, file reader) implements the same two methods and slots in without
touching transform or load code. The synthetic implementation here generates
internally consistent retail data via a multiplicative DGP, with stockouts
emerging from an explicit per-warehouse-SKU inventory simulation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from src.config import Config


class DataSource(Protocol):
    """Two extract methods. Implementations may read files, hit a DB, or
    generate data synthetically."""

    def extract_sales(self) -> pd.DataFrame: ...

    def extract_inventory(self) -> pd.DataFrame: ...


@dataclass
class _Generated:
    sales: pd.DataFrame
    inventory: pd.DataFrame
    params: dict


def apply_carryover(promo: np.ndarray, decay: float) -> np.ndarray:
    """Geometric carryover along axis 0: out_t = promo_t + decay * out_{t-1}."""
    out = np.zeros_like(promo, dtype=float)
    if len(out) == 0:
        return out
    out[0] = promo[0]
    for t in range(1, len(promo)):
        out[t] = promo[t] + decay * out[t - 1]
    return out


def _draw_sku_table(rng: np.random.Generator, cfg: Config) -> pd.DataFrame:
    """Per-SKU parameters drawn once. SKUs are assigned to categories round-robin."""
    n = cfg.skus.count
    cat_count = cfg.skus.categories
    sku_ids = [f"SKU{i + 1:02d}" for i in range(n)]
    cat_names = [f"CAT_{chr(ord('A') + c)}" for c in range(cat_count)]
    categories = [cat_names[i % cat_count] for i in range(n)]

    baseline = rng.uniform(*cfg.skus.baseline_range, size=n)
    trend = rng.uniform(*cfg.skus.trend_range, size=n)
    price = rng.uniform(*cfg.skus.price_range, size=n)
    lead_time = rng.integers(
        cfg.inventory.lead_time_range[0],
        cfg.inventory.lead_time_range[1] + 1,
        size=n,
    )
    return pd.DataFrame(
        {
            "sku_id": sku_ids,
            "category": categories,
            "baseline": baseline,
            "trend": trend,
            "price": price,
            "lead_time": lead_time,
        }
    )


def _draw_category_lifts(
    rng: np.random.Generator, cfg: Config, sku_table: pd.DataFrame
) -> dict[str, float]:
    cats = sorted(sku_table["category"].unique())
    lifts = rng.uniform(*cfg.categories.promo_lift_range, size=len(cats))
    return {c: float(l) for c, l in zip(cats, lifts)}


def _draw_promo_schedule(
    rng: np.random.Generator, n_days: int, n_skus: int, cfg: Config
) -> tuple[np.ndarray, np.ndarray]:
    """Per-SKU promo schedule honoring the configured cooldown.

    Walks day by day. On each eligible (non-cooldown) day, flips a Bernoulli(p).
    On a hit, schedules a 1-3 day promo with a discount drawn from the configured
    set, then enters a cooldown of `min_gap_days` after the promo ends.

    Returns (promo_flag, discount_pct), both shaped [n_days, n_skus].
    """
    flag = np.zeros((n_days, n_skus), dtype=bool)
    disc = np.zeros((n_days, n_skus), dtype=int)
    p = cfg.promo.daily_probability
    gap = cfg.promo.min_gap_days
    dur_lo, dur_hi = cfg.promo.duration_range
    options = np.array(cfg.promo.discount_options, dtype=int)

    for s in range(n_skus):
        d = 0
        while d < n_days:
            if rng.random() < p:
                duration = int(rng.integers(dur_lo, dur_hi + 1))
                discount = int(rng.choice(options))
                end = min(d + duration, n_days)
                flag[d:end, s] = True
                disc[d:end, s] = discount
                d = end + gap
            else:
                d += 1
    return flag, disc


def _compute_intended_demand(
    rng: np.random.Generator,
    n_days: int,
    sku_table: pd.DataFrame,
    promo_flag: np.ndarray,
    cfg: Config,
    cat_lifts: dict[str, float],
    seasonality: np.ndarray,
    dow: np.ndarray,
) -> np.ndarray:
    """Pre-clip demand grid [day, sku, store] from the multiplicative DGP."""
    n_skus = len(sku_table)
    n_stores = cfg.stores.count
    sigma = cfg.noise.log_sigma
    decay = cfg.carryover.decay

    carryover = np.zeros_like(promo_flag, dtype=float)
    for s in range(n_skus):
        carryover[:, s] = apply_carryover(promo_flag[:, s].astype(float), decay)

    lift_per_sku = np.array([cat_lifts[c] for c in sku_table["category"]])
    t = np.arange(n_days)
    seasonality_t = seasonality[dow]
    trend_t = 1.0 + np.outer(t, sku_table["trend"].to_numpy())
    promo_t = 1.0 + carryover * lift_per_sku
    base_per_sku = sku_table["baseline"].to_numpy()
    mean_chain = base_per_sku * seasonality_t[:, None] * trend_t * promo_t
    mean_per_store = mean_chain / n_stores

    # Mean-1 multiplicative log-normal noise per (day, sku, store)
    z = rng.standard_normal(size=(n_days, n_skus, n_stores))
    noise = np.exp(sigma * z - 0.5 * sigma ** 2)

    return mean_per_store[:, :, None] * noise


def _proportional_clip(per_store_demand: list[int], available: int) -> list[int]:
    """Allocate `available` units across stores in proportion to their demand.

    Floor-allocates each store's share, then distributes the residual to stores
    with the largest fractional remainders. Sum of result == min(sum(demand), available).
    """
    total = sum(per_store_demand)
    if total <= available:
        return list(per_store_demand)
    if available <= 0 or total == 0:
        return [0] * len(per_store_demand)
    floor_alloc = [d * available // total for d in per_store_demand]
    residual = available - sum(floor_alloc)
    fracs = sorted(
        (((d * available) % total, i) for i, d in enumerate(per_store_demand)),
        reverse=True,
    )
    out = list(floor_alloc)
    for _, i in fracs[:residual]:
        out[i] += 1
    return out


def _simulate_inventory(
    intended_demand: np.ndarray,
    sku_table: pd.DataFrame,
    store_to_warehouse: list[int],
    n_warehouses: int,
    cfg: Config,
    dates: pd.DatetimeIndex,
    promo_flag: np.ndarray,
    discount_pct: np.ndarray,
    sku_ids: list[str],
    sku_categories: list[str],
    store_ids: list[str],
    warehouse_ids: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-(warehouse, sku) inventory walk producing emergent stockouts.

    For each day: receive arriving orders, fulfill assigned-store demand
    (clipping to available stock when short), update inventory, and place a
    reorder under an (s, S) policy when inventory position drops to the reorder
    point. Per-store sales are derived from the warehouse-level fulfillment via
    proportional clipping when there's a stockout.
    """
    n_days, n_skus, n_stores = intended_demand.shape

    intended_int = np.maximum(np.rint(intended_demand).astype(int), 0)

    stores_per_w: list[list[int]] = [[] for _ in range(n_warehouses)]
    for store_idx, w_idx in enumerate(store_to_warehouse):
        stores_per_w[w_idx].append(store_idx)

    sku_baselines = sku_table["baseline"].to_numpy()
    sku_lead_times = sku_table["lead_time"].to_numpy()
    sku_prices = sku_table["price"].to_numpy()

    sales_rows: list[dict] = []
    inventory_rows: list[dict] = []

    for w in range(n_warehouses):
        assigned = stores_per_w[w]
        share = len(assigned) / n_stores

        for s in range(n_skus):
            expected_daily = float(sku_baselines[s] * share)
            init_stock = int(round(expected_daily * cfg.inventory.initial_stock_days))
            reorder_point = int(round(expected_daily * cfg.inventory.reorder_point_days))
            reorder_target = int(round(expected_daily * cfg.inventory.reorder_target_days))
            lead_time = int(sku_lead_times[s])
            price = float(sku_prices[s])

            units_on_hand = init_stock
            pending: list[tuple[int, int]] = []

            for d in range(n_days):
                received = sum(u for (a, u) in pending if a == d)
                pending = [(a, u) for (a, u) in pending if a != d]
                units_on_hand += received

                per_store = [int(intended_int[d, s, st]) for st in assigned]
                total_intended = sum(per_store)

                if total_intended == 0:
                    sold_per_store = [0] * len(assigned)
                    stockout = False
                elif total_intended <= units_on_hand:
                    sold_per_store = per_store
                    stockout = False
                else:
                    sold_per_store = _proportional_clip(per_store, units_on_hand)
                    stockout = True

                sold_total = sum(sold_per_store)
                units_on_hand -= sold_total

                inventory_position = units_on_hand + sum(u for _, u in pending)
                if inventory_position <= reorder_point:
                    order_qty = max(0, reorder_target - inventory_position)
                    if order_qty > 0:
                        pending.append((d + lead_time, order_qty))

                inventory_rows.append(
                    {
                        "warehouse_id": warehouse_ids[w],
                        "sku_id": sku_ids[s],
                        "date": dates[d].date(),
                        "units_on_hand": int(units_on_hand),
                        "units_received": int(received),
                        "supplier_lead_time_days": lead_time,
                        "reorder_point": reorder_point,
                        "stockout_flag": bool(stockout),
                    }
                )

                promo = bool(promo_flag[d, s])
                pct = int(discount_pct[d, s]) if promo else 0
                price_factor = 1.0 - pct / 100.0
                for st, sold in zip(assigned, sold_per_store):
                    revenue = float(sold) * price * price_factor
                    sales_rows.append(
                        {
                            "store_id": store_ids[st],
                            "sku_id": sku_ids[s],
                            "category": sku_categories[s],
                            "date": dates[d].date(),
                            "units_sold": int(sold),
                            "revenue": round(revenue, 4),
                            "promotional_flag": promo,
                            "discount_pct": pct,
                        }
                    )

    sales_df = (
        pd.DataFrame(sales_rows)
        .sort_values(["date", "store_id", "sku_id"])
        .reset_index(drop=True)
    )
    inventory_df = (
        pd.DataFrame(inventory_rows)
        .sort_values(["date", "warehouse_id", "sku_id"])
        .reset_index(drop=True)
    )
    return sales_df, inventory_df


def _generate(cfg: Config) -> _Generated:
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.date_range.start, periods=cfg.date_range.days, freq="D")
    dow = np.asarray(dates.weekday)

    sku_table = _draw_sku_table(rng, cfg)
    cat_lifts = _draw_category_lifts(rng, cfg, sku_table)
    promo_flag, discount_pct = _draw_promo_schedule(
        rng, cfg.date_range.days, cfg.skus.count, cfg
    )

    seasonality = np.array(cfg.weekly_seasonality.values)
    intended = _compute_intended_demand(
        rng, cfg.date_range.days, sku_table, promo_flag, cfg, cat_lifts, seasonality, dow
    )

    store_ids = [f"S{i + 1:02d}" for i in range(cfg.stores.count)]
    warehouse_ids = [f"W{i + 1:02d}" for i in range(cfg.warehouses.count)]

    sales_df, inventory_df = _simulate_inventory(
        intended_demand=intended,
        sku_table=sku_table,
        store_to_warehouse=cfg.warehouses.store_to_warehouse,
        n_warehouses=cfg.warehouses.count,
        cfg=cfg,
        dates=dates,
        promo_flag=promo_flag,
        discount_pct=discount_pct,
        sku_ids=sku_table["sku_id"].tolist(),
        sku_categories=sku_table["category"].tolist(),
        store_ids=store_ids,
        warehouse_ids=warehouse_ids,
    )

    params = {
        "config": {
            "seed": cfg.seed,
            "decay": cfg.carryover.decay,
            "noise_log_sigma": cfg.noise.log_sigma,
            "weekly_seasonality": list(cfg.weekly_seasonality.values),
            "date_range": {
                "start": cfg.date_range.start.isoformat(),
                "days": cfg.date_range.days,
            },
            "promo": {
                "daily_probability": cfg.promo.daily_probability,
                "min_gap_days": cfg.promo.min_gap_days,
            },
        },
        "store_to_warehouse": {
            store_ids[i]: warehouse_ids[w]
            for i, w in enumerate(cfg.warehouses.store_to_warehouse)
        },
        "category_promo_lifts": cat_lifts,
        "skus": [
            {
                "sku_id": r["sku_id"],
                "category": r["category"],
                "baseline": float(r["baseline"]),
                "trend": float(r["trend"]),
                "price": float(r["price"]),
                "lead_time": int(r["lead_time"]),
            }
            for r in sku_table.to_dict(orient="records")
        ],
    }
    return _Generated(sales=sales_df, inventory=inventory_df, params=params)


class SyntheticDataSource:
    """DataSource backed by a deterministic synthetic generator.

    Generation runs once per instance and is cached. Same Config + same seed
    produces identical output.
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._cache: _Generated | None = None

    def _materialize(self) -> _Generated:
        if self._cache is None:
            self._cache = _generate(self.cfg)
        return self._cache

    def extract_sales(self) -> pd.DataFrame:
        return self._materialize().sales.copy()

    def extract_inventory(self) -> pd.DataFrame:
        return self._materialize().inventory.copy()

    def write_outputs(self) -> None:
        gen = self._materialize()
        data_dir = Path(self.cfg.paths.data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        gen.sales.to_parquet(data_dir / "store_sales.parquet", index=False)
        gen.inventory.to_parquet(data_dir / "warehouse_inventory.parquet", index=False)
        params_path = Path(self.cfg.paths.generator_params_file)
        params_path.parent.mkdir(parents=True, exist_ok=True)
        params_path.write_text(json.dumps(gen.params, indent=2, default=str))


class ParquetDataSource:
    """DataSource backed by parquet files on disk.

    Reads the two raw files written by SyntheticDataSource (or any upstream
    system that conforms to the same column schema). Date columns are
    normalized to python date objects so schema validation behaves
    identically to the in-memory synthetic source.
    """

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)

    @staticmethod
    def _to_date(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df

    def extract_sales(self) -> pd.DataFrame:
        return self._to_date(pd.read_parquet(self.data_dir / "store_sales.parquet"))

    def extract_inventory(self) -> pd.DataFrame:
        return self._to_date(
            pd.read_parquet(self.data_dir / "warehouse_inventory.parquet")
        )
