"""Phase 3: per-SKU OLS demand forecasts with block bootstrap.

Reads the loaded DuckDB analytics warehouse, builds a SKU-day panel,
applies the spec's locked carryover transform (decay=0.5), fits one OLS
per SKU, bootstraps with 14-day blocks for 500 iterations, and produces
recursive 30-day forecasts with 90% confidence bands.

A small sensitivity check at decay in {0.3, 0.5, 0.7} runs alongside the
official model so the README can report which fit the held-out window
best.

Locked decisions (see README modeling section):
  - decay = 0.5 (config), with sensitivity at {0.3, 0.5, 0.7}
  - block bootstrap, length 14, 500 iterations
  - recursive multi-step forecast (horizon 30 > max lag 7)
  - per-SKU OLS, no global pooling
  - bootstrap initialized with original training y's last 7 values
    (parameter uncertainty; initial conditions held fixed)
  - held-out window uses observed promos (only lag features recurse)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import Config, load_config  # noqa: E402
from src.datasource import apply_carryover  # noqa: E402


HORIZON: int = 30
LAGS: tuple[int, ...] = (1, 7)
N_BOOT: int = 500
BLOCK_LEN: int = 14
CI_LOW_PCT: int = 5
CI_HIGH_PCT: int = 95
DECAY_GRID: tuple[float, ...] = (0.3, 0.5, 0.7)
MIN_FIT_ROWS: int = 60


@dataclass
class SKUResult:
    sku_id: str
    feature_names: list[str]
    point_beta: np.ndarray
    boot_betas: np.ndarray
    train_dates: pd.DatetimeIndex
    train_y: np.ndarray
    test_dates: pd.DatetimeIndex
    test_y: np.ndarray
    point_forecast: np.ndarray
    band_low: np.ndarray
    band_high: np.ndarray
    test_mae: float = field(default=float("nan"))


def load_sku_panel(con: duckdb.DuckDBPyConnection, decay: float) -> pd.DataFrame:
    """Aggregate fact_sales to (sku_id, date) and apply carryover per SKU."""
    df = con.execute(
        """
        SELECT sku_id, date,
               SUM(units_sold) AS units_sold,
               MAX(promotional_flag) AS promotional_flag
        FROM fact_sales
        GROUP BY sku_id, date
        ORDER BY sku_id, date
        """
    ).df()
    df["date"] = pd.to_datetime(df["date"])
    pieces = []
    for _, g in df.groupby("sku_id", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        g["carryover_promo"] = apply_carryover(
            g["promotional_flag"].astype(float).to_numpy(), decay
        )
        pieces.append(g)
    return pd.concat(pieces, ignore_index=True)


def build_design(
    series: pd.DataFrame, with_trend: bool = True
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, pd.DatetimeIndex]:
    """Build (X, y, feature_names, valid_mask, dates) for one SKU's full timeline.

    Features: const, lag_1, lag_7, dow_0..dow_5 (Sunday is reference),
    carryover_promo, optional trend (raw day index). The valid mask is True
    where every column is non-NaN — i.e., from day max(LAGS) onward.
    """
    df = series.sort_values("date").reset_index(drop=True)
    y = df["units_sold"].to_numpy(dtype=float)
    n = len(df)

    cols: list[np.ndarray] = [np.ones(n)]
    names: list[str] = ["const"]

    for lag in LAGS:
        x = np.full(n, np.nan)
        x[lag:] = y[:-lag]
        cols.append(x)
        names.append(f"lag_{lag}")

    dates = pd.to_datetime(df["date"])
    dow = dates.dt.dayofweek.to_numpy()
    for d in range(6):
        cols.append((dow == d).astype(float))
        names.append(f"dow_{d}")

    cols.append(df["carryover_promo"].to_numpy())
    names.append("carryover_promo")

    if with_trend:
        cols.append(np.arange(n, dtype=float))
        names.append("trend")

    X = np.column_stack(cols)
    valid = ~np.isnan(X).any(axis=1)
    return X, y, names, valid, dates


def fit_ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    residuals = y - fitted
    return beta, fitted, residuals


def block_bootstrap_residuals(
    residuals: np.ndarray,
    block_len: int,
    n_target: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Moving-block bootstrap: draw overlapping blocks with replacement,
    truncate the final block to fit n_target."""
    n = len(residuals)
    n_blocks = n - block_len + 1
    if n_blocks <= 0:
        raise ValueError(
            f"residual series ({n}) shorter than block length ({block_len})"
        )
    out = np.empty(n_target)
    pos = 0
    while pos < n_target:
        start = int(rng.integers(0, n_blocks))
        take = min(block_len, n_target - pos)
        out[pos : pos + take] = residuals[start : start + take]
        pos += take
    return out


def recursive_forecast(
    beta: np.ndarray,
    feature_names: list[str],
    last_y: np.ndarray,
    horizon_features: np.ndarray,
) -> np.ndarray:
    """Forecast `len(horizon_features)` days, recursively substituting
    forecasts into the lag columns.

    `horizon_features` carries observed dow / carryover / trend / const
    values for the forecast period; the lag_1 and lag_7 columns are
    overwritten in place each step. `last_y` is the last 7 actuals from
    training (chronological).
    """
    horizon = len(horizon_features)
    lag1_idx = feature_names.index("lag_1")
    lag7_idx = feature_names.index("lag_7")

    X_h = horizon_features.copy()
    history: list[float] = list(last_y[-7:])
    y_hat = np.empty(horizon)
    for h in range(horizon):
        X_h[h, lag1_idx] = history[-1]
        X_h[h, lag7_idx] = history[-7]
        y_hat[h] = X_h[h] @ beta
        history.append(float(y_hat[h]))
    return y_hat


def fit_and_forecast_sku(
    panel: pd.DataFrame,
    sku_id: str,
    n_boot: int,
    rng: np.random.Generator,
) -> SKUResult | None:
    """Train on all-but-last-30, bootstrap, recursively forecast 30 days."""
    series = panel[panel["sku_id"] == sku_id]
    X_full, y_full, names, valid, dates_full = build_design(series, with_trend=True)

    all_idx = np.arange(len(y_full))
    test_idx = all_idx[-HORIZON:]
    train_idx_all = all_idx[:-HORIZON]
    train_idx = train_idx_all[valid[train_idx_all]]

    if len(train_idx) < MIN_FIT_ROWS:
        return None

    X_train = X_full[train_idx]
    y_train = y_full[train_idx]
    train_dates = dates_full.iloc[train_idx]
    test_dates = dates_full.iloc[test_idx]
    y_test = y_full[test_idx]

    point_beta, fitted, residuals = fit_ols(X_train, y_train)

    horizon_features = X_full[test_idx].copy()
    lag1_idx = names.index("lag_1")
    lag7_idx = names.index("lag_7")
    horizon_features[:, lag1_idx] = np.nan  # overwritten by recursive_forecast
    horizon_features[:, lag7_idx] = np.nan

    last_y = y_full[train_idx_all][-7:]

    point_forecast = recursive_forecast(point_beta, names, last_y, horizon_features)

    boot_betas = np.empty((n_boot, len(point_beta)))
    boot_forecasts = np.empty((n_boot, HORIZON))
    for i in range(n_boot):
        e = block_bootstrap_residuals(residuals, BLOCK_LEN, len(residuals), rng)
        y_boot = fitted + e
        beta_b, _, _ = fit_ols(X_train, y_boot)
        boot_betas[i] = beta_b
        boot_forecasts[i] = recursive_forecast(beta_b, names, last_y, horizon_features)

    band_low = np.percentile(boot_forecasts, CI_LOW_PCT, axis=0)
    band_high = np.percentile(boot_forecasts, CI_HIGH_PCT, axis=0)
    test_mae = float(np.mean(np.abs(point_forecast - y_test)))

    return SKUResult(
        sku_id=sku_id,
        feature_names=names,
        point_beta=point_beta,
        boot_betas=boot_betas,
        train_dates=pd.DatetimeIndex(train_dates.values),
        train_y=y_train,
        test_dates=pd.DatetimeIndex(test_dates.values),
        test_y=y_test,
        point_forecast=point_forecast,
        band_low=band_low,
        band_high=band_high,
        test_mae=test_mae,
    )


def coefficients_long(results: list[SKUResult]) -> pd.DataFrame:
    """Long-format coefficients table: bootstrap mean / SE / 90% CI per
    (sku_id, feature)."""
    rows = []
    for r in results:
        means = r.boot_betas.mean(axis=0)
        stds = r.boot_betas.std(axis=0, ddof=1)
        lows = np.percentile(r.boot_betas, CI_LOW_PCT, axis=0)
        highs = np.percentile(r.boot_betas, CI_HIGH_PCT, axis=0)
        for i, name in enumerate(r.feature_names):
            rows.append(
                {
                    "sku_id": r.sku_id,
                    "feature": name,
                    "coefficient": float(means[i]),
                    "std_error": float(stds[i]),
                    "ci_low_90": float(lows[i]),
                    "ci_high_90": float(highs[i]),
                }
            )
    return pd.DataFrame(rows)


def decay_sensitivity(
    con: duckdb.DuckDBPyConnection, sku_ids: list[str]
) -> pd.DataFrame:
    """For each decay in DECAY_GRID: per-SKU held-out MAE (point forecast,
    no bootstrap), then mean across SKUs."""
    rows = []
    for decay in DECAY_GRID:
        panel = load_sku_panel(con, decay)
        per_sku_mae: list[float] = []
        for sku in sku_ids:
            series = panel[panel["sku_id"] == sku]
            X_full, y_full, names, valid, _ = build_design(series, with_trend=True)
            all_idx = np.arange(len(y_full))
            test_idx = all_idx[-HORIZON:]
            train_idx_all = all_idx[:-HORIZON]
            train_idx = train_idx_all[valid[train_idx_all]]
            if len(train_idx) < MIN_FIT_ROWS:
                continue
            beta, _, _ = fit_ols(X_full[train_idx], y_full[train_idx])
            horizon_features = X_full[test_idx].copy()
            horizon_features[:, names.index("lag_1")] = np.nan
            horizon_features[:, names.index("lag_7")] = np.nan
            last_y = y_full[train_idx_all][-7:]
            forecast = recursive_forecast(beta, names, last_y, horizon_features)
            per_sku_mae.append(float(np.mean(np.abs(forecast - y_full[test_idx]))))
        rows.append({"decay": decay, "mean_mae": float(np.mean(per_sku_mae))})
    return pd.DataFrame(rows)


def plot_forecasts(results: list[SKUResult], out_path: Path) -> None:
    """Small-multiples chart. Recent training history + held-out actuals +
    point forecast + 90% confidence band, one panel per SKU."""
    n = len(results)
    cols = 2
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(14, 2.6 * rows_n), sharex=False)
    axes = np.atleast_2d(axes).flatten()

    recent_n = 60
    for ax, r in zip(axes, results):
        ax.plot(
            r.train_dates[-recent_n:], r.train_y[-recent_n:],
            color="#444", lw=0.9, label="actuals (train)",
        )
        ax.plot(r.test_dates, r.test_y, color="#222", lw=1.4, label="actuals (held-out)")
        ax.plot(r.test_dates, r.point_forecast, color="#1f77b4", lw=1.4, label="forecast")
        ax.fill_between(
            r.test_dates, r.band_low, r.band_high,
            color="#1f77b4", alpha=0.20, label="90% CI",
        )
        ax.set_title(f"{r.sku_id}  (held-out MAE={r.test_mae:.1f})", fontsize=10)
        ax.tick_params(axis="x", labelrotation=25, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

    for ax in axes[len(results):]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    # Reserve top strip for suptitle (top row) + legend (below it), so
    # neither collides with the first panel row.
    fig.suptitle(
        "Per-SKU 30-day forecast with 90% confidence band",
        y=0.995, fontsize=13,
    )
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.965),
        ncol=4, frameon=False, fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main(config_path: str = "config/default.yaml") -> int:
    cfg = load_config(config_path)
    db_path = cfg.paths.duckdb_file
    if not Path(db_path).exists():
        print(
            f"error: {db_path} not found. Run `make pipeline` first.",
            file=sys.stderr,
        )
        return 2

    con = duckdb.connect(db_path, read_only=True)
    try:
        sku_ids = sorted(
            con.execute("SELECT DISTINCT sku_id FROM fact_sales").df()["sku_id"]
        )
        decay = cfg.carryover.decay
        rng = np.random.default_rng(cfg.seed)
        panel = load_sku_panel(con, decay)

        results: list[SKUResult] = []
        skipped: list[str] = []
        for sku in sku_ids:
            r = fit_and_forecast_sku(panel, sku, N_BOOT, rng)
            if r is None:
                skipped.append(sku)
                print(f"  skip: {sku} (insufficient training rows)")
            else:
                results.append(r)
                print(f"  fit:  {sku}  test_mae={r.test_mae:6.1f}")

        sens = decay_sensitivity(con, sku_ids)
    finally:
        con.close()

    print("\n=== decay sensitivity (mean held-out MAE across SKUs) ===")
    print(sens.to_string(index=False, float_format="%.2f"))
    best = float(sens.loc[sens["mean_mae"].idxmin(), "decay"])
    print(f"  best decay on this data: {best}")

    out_dir = Path(cfg.paths.outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    coef_df = coefficients_long(results)
    coef_path = out_dir / "coefficients.csv"
    coef_df.to_csv(coef_path, index=False, float_format="%.6f")
    print(f"\nwrote {coef_path}  ({len(coef_df)} rows)")

    sens_path = out_dir / "decay_sensitivity.csv"
    sens.to_csv(sens_path, index=False, float_format="%.6f")
    print(f"wrote {sens_path}")

    chart_path = out_dir / "forecast_chart.png"
    plot_forecasts(results, chart_path)
    print(f"wrote {chart_path}")

    if skipped:
        print(f"\nskipped: {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
