"""Promo schedule must respect the configured cooldown.

Within a SKU, the gap between the end of one promo run and the start of the
next must be at least min_gap_days. The promotional flag is identical
across stores for the same (sku, date), so we collapse to that grain first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config


def test_min_gap_between_promo_runs_respected(cfg: Config, sales: pd.DataFrame):
    by_sku_date = (
        sales.drop_duplicates(["sku_id", "date"])
        .sort_values(["sku_id", "date"])
    )
    min_gap = cfg.promo.min_gap_days

    for sku_id, group in by_sku_date.groupby("sku_id"):
        flags = group["promotional_flag"].to_numpy()
        if not flags.any():
            continue
        prev_false = np.concatenate(([True], ~flags[:-1]))
        next_false = np.concatenate((~flags[1:], [True]))
        starts = np.where(flags & prev_false)[0]
        ends = np.where(flags & next_false)[0]
        if len(starts) <= 1:
            continue
        gaps = starts[1:] - ends[:-1] - 1
        assert (gaps >= min_gap).all(), (
            f"{sku_id}: gaps {gaps.tolist()} violate min_gap_days={min_gap}"
        )
