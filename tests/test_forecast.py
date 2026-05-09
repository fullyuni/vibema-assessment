"""Bootstrap and forecast invariants the spec calls out.

The CI band must be finite (no inf/NaN leaking from a bad fit) and have
strictly positive width — a degenerate band would mean the bootstrap
collapsed to a point estimate, which would silently undercommunicate
uncertainty to whoever consumes the forecast.

Forecast length must equal the configured horizon for every fitted SKU
so downstream consumers (the chart, the operational reader) can rely on
a single shape contract.
"""
from __future__ import annotations

import numpy as np

from src.forecast import HORIZON, SKUResult


def test_bootstrap_ci_is_finite_and_strictly_positive_width(
    forecast_results: list[SKUResult],
):
    assert len(forecast_results) > 0, "no SKUs fit — fixture is vacuous"
    for r in forecast_results:
        assert np.all(np.isfinite(r.band_low)), f"{r.sku_id}: non-finite band_low"
        assert np.all(np.isfinite(r.band_high)), f"{r.sku_id}: non-finite band_high"
        widths = r.band_high - r.band_low
        assert (widths > 0).all(), (
            f"{r.sku_id}: degenerate CI band on "
            f"{(widths <= 0).sum()} of {len(widths)} forecast days"
        )


def test_forecast_outputs_match_configured_horizon(
    forecast_results: list[SKUResult],
):
    for r in forecast_results:
        assert len(r.point_forecast) == HORIZON, (
            f"{r.sku_id}: point_forecast length {len(r.point_forecast)} != {HORIZON}"
        )
        assert len(r.band_low) == HORIZON
        assert len(r.band_high) == HORIZON
        assert len(r.test_dates) == HORIZON
        assert len(r.test_y) == HORIZON
