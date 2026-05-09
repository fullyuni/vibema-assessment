"""Phase 1 entry point: generate synthetic data and write parquet + params snapshot.

Usage (inside the container, via Make):
    make generate

Equivalent direct invocation:
    python -m src.generate
"""
from __future__ import annotations

import sys
from pathlib import Path

from src.config import load_config
from src.datasource import SyntheticDataSource


def main(config_path: str = "config/default.yaml") -> int:
    cfg = load_config(config_path)
    src = SyntheticDataSource(cfg)
    src.write_outputs()

    sales = src.extract_sales()
    inv = src.extract_inventory()
    data_dir = Path(cfg.paths.data_dir)
    print(f"sales:     {len(sales):>6} rows -> {data_dir / 'store_sales.parquet'}")
    print(f"inventory: {len(inv):>6} rows -> {data_dir / 'warehouse_inventory.parquet'}")
    print(f"params snapshot:        -> {cfg.paths.generator_params_file}")

    stockout_rate = inv["stockout_flag"].mean()
    promo_rate = sales["promotional_flag"].mean()
    print(
        f"sanity: stockout_rate={stockout_rate:.1%} "
        f"promo_rate={promo_rate:.1%} "
        f"date_range=[{sales['date'].min()}, {sales['date'].max()}]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
