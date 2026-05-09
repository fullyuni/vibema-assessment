"""Cross-field config validation. Field-level checks are pydantic's job;
the cross-field rule (one warehouse-mapping entry per store) lives in
Config.cross_validate and needs its own coverage so a typo in YAML fails
loudly at load time rather than producing silently-wrong data."""
from __future__ import annotations

import pytest

from src.config import Config


def test_store_warehouse_mapping_length_must_match_store_count(cfg: Config):
    bad = cfg.model_copy(deep=True)
    bad.warehouses.store_to_warehouse = [0, 0]  # 3 stores, 2 entries
    with pytest.raises(ValueError, match="store_to_warehouse"):
        bad.cross_validate()
