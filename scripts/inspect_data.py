"""One-shot inspection of generated parquet files. Not part of the deliverable."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def main() -> None:
    sales = pd.read_parquet("data/store_sales.parquet")
    inv = pd.read_parquet("data/warehouse_inventory.parquet")
    params = json.loads(Path("data/_generator_params.json").read_text())

    print("=== sales head ===")
    print(sales.head(3).to_string())
    print()
    print("=== inventory head ===")
    print(inv.head(3).to_string())

    print("\n=== dtypes ===")
    print("sales:")
    print(sales.dtypes.to_string())
    print("\ninventory:")
    print(inv.dtypes.to_string())

    print("\n=== invariants ===")
    print(f"  sales rows:     {len(sales):>6}  expected {3*10*365}")
    print(f"  inventory rows: {len(inv):>6}  expected {2*10*365}")
    print(f"  units_sold >= 0: {(sales['units_sold'] >= 0).all()}")
    print(f"  revenue >= 0:    {(sales['revenue'] >= 0).all()}")
    print(f"  units_on_hand >= 0: {(inv['units_on_hand'] >= 0).all()}")

    # Stockout rate by SKU joined with metadata
    sku_meta = pd.DataFrame(params["skus"]).set_index("sku_id")
    by_sku = (
        inv.groupby("sku_id")["stockout_flag"].mean().to_frame("stockout_rate")
        .join(sku_meta[["category", "lead_time", "baseline"]])
        .sort_values("stockout_rate", ascending=False)
    )
    print("\n=== stockout rate by SKU ===")
    print(by_sku.to_string(float_format=lambda x: f"{x:.3f}"))

    # Naive promo lift sanity (raw means, not the model's)
    means = sales.groupby(["sku_id", "promotional_flag"])["units_sold"].mean().unstack()
    means["raw_lift_pct"] = (means[True] / means[False] - 1.0) * 100
    means = means.join(sku_meta[["category"]])
    print("\n=== naive promo lift (raw means; not model output) ===")
    print(means.to_string(float_format=lambda x: f"{x:.2f}"))

    print("\n=== category truth (from generator) ===")
    print(json.dumps(params["category_promo_lifts"], indent=2))

    # Stockout-on-empty check: every stockout row should have units_on_hand <= a small threshold
    sout = inv[inv["stockout_flag"]]
    print(f"\n=== stockouts: {len(sout)} rows, max units_on_hand on stockout days = {sout['units_on_hand'].max()}")


if __name__ == "__main__":
    main()
