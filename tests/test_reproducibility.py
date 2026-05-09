"""Same Config + same seed must produce identical sales and inventory frames.
This is the foundation of every other invariant — without it, debugging a
bad row becomes a moving target."""
from __future__ import annotations

import pandas as pd

from src.config import Config
from src.datasource import SyntheticDataSource


def test_same_seed_produces_identical_output(cfg: Config):
    a = SyntheticDataSource(cfg).extract_sales()
    b = SyntheticDataSource(cfg).extract_sales()
    pd.testing.assert_frame_equal(a, b)

    a_inv = SyntheticDataSource(cfg).extract_inventory()
    b_inv = SyntheticDataSource(cfg).extract_inventory()
    pd.testing.assert_frame_equal(a_inv, b_inv)
