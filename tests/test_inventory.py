"""Inventory invariants the spec calls out explicitly.

Mass balance is the strongest version of the assessment's
'units_sold cannot exceed units_on_hand' rule: today's on-hand must equal
yesterday's on-hand plus today's receipts minus today's sales. If that
holds, nothing was sold from thin air.

Stockouts must be emergent — they fire only when on-hand actually depletes,
not as a random flag.
"""
from __future__ import annotations

import pandas as pd

from src.config import Config


def test_stockouts_only_when_inventory_depleted(inventory: pd.DataFrame):
    flagged = inventory[inventory["stockout_flag"]]
    assert len(flagged) > 0, "no stockouts in the data — emergence test is vacuous"
    assert (flagged["units_on_hand"] == 0).all()


def test_inventory_mass_balance_against_sales(
    cfg: Config, sales: pd.DataFrame, inventory: pd.DataFrame
):
    store_to_warehouse = {
        f"S{i + 1:02d}": f"W{w + 1:02d}"
        for i, w in enumerate(cfg.warehouses.store_to_warehouse)
    }
    s = sales.copy()
    s["warehouse_id"] = s["store_id"].map(store_to_warehouse)
    sales_by_wsd = (
        s.groupby(["warehouse_id", "sku_id", "date"], as_index=False)["units_sold"]
        .sum()
    )

    inv = inventory.sort_values(["warehouse_id", "sku_id", "date"]).copy()
    inv["prev_on_hand"] = (
        inv.groupby(["warehouse_id", "sku_id"])["units_on_hand"].shift(1)
    )

    merged = inv.merge(sales_by_wsd, on=["warehouse_id", "sku_id", "date"])
    merged = merged.dropna(subset=["prev_on_hand"])  # day 0 has no prior

    expected = merged["prev_on_hand"] + merged["units_received"] - merged["units_sold"]
    actual = merged["units_on_hand"]
    diff = (expected - actual).abs()
    assert (diff == 0).all(), (
        f"mass-balance violated on {(diff != 0).sum()} of {len(merged)} rows"
    )
