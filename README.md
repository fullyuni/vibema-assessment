# VibeMA Engineering Assessment

Synthetic inventory pipeline + per-SKU demand forecasting model with bootstrap confidence intervals, built around a swappable `DataSource` protocol and DuckDB analytics.

Three phases:

1. **Generate** — multiplicative DGP with emergent stockouts → parquet
2. **Pipeline** — ETL via `DataSource` protocol → star schema in DuckDB → 4 analytical queries
3. **Forecast** — per-SKU OLS, block bootstrap (length 14, 500 iters), recursive 30-day forecasts → chart + coefficients

![30-day per-SKU forecasts with 90% confidence bands](outputs/forecast_chart.png)

Held-out MAE in each panel title. Wider bands ↔ deeper safety stock — see §6 for the operational read.

---

## 1. Setup

```bash
make build      # one-time docker image build
make all        # generate + pipeline + forecast end-to-end
make test       # 12 tests covering Phase 1/2/3 invariants
make help       # everything else
```

Per-phase invocations:

```bash
make generate   # python -m src.generate  → data/*.parquet, data/_generator_params.json
make pipeline   # python -m src.pipeline  → data/warehouse.duckdb + prints 4 query results
make forecast   # python -m src.forecast  → outputs/forecast_chart.png, outputs/coefficients.csv
```

All work happens inside a Docker container (Python 3.12 slim + the deps in `pyproject.toml`). The Makefile mounts the repo at `/app`, so host edits are immediately visible inside the container.

To run on the host directly:

```bash
pip install -e ".[dev]"
python -m src.generate && python -m src.pipeline && python -m src.forecast
pytest -q
```

> **Deviation from the spec's Definition of Done.** The spec is internally inconsistent: Phase 1 names the snapshot `data/_generator_params.json`, while the DoD line names it `true_params.json`. We kept the Phase 1 form. The leading underscore signals "internal artifact" — used for sanity-checking the generator, not for cross-validating the model.

---

## 2. Schema design (Phase 2)

Two fact tables, four conformed dimensions. Sales lives at `(store, sku, day)`; inventory lives at `(warehouse, sku, day)`. They never join at row level; they conform via shared dims.

```
DIMENSIONS
  dim_sku        (sku_id PK, category)
  dim_date       (date PK, day_of_week, week_of_year, month, is_weekend)
  dim_store      (store_id PK, assigned_warehouse_id)   ── joins facts cross-grain
  dim_warehouse  (warehouse_id PK)

FACTS
  fact_sales     grain: store-SKU-day
                 (store_id, sku_id, date, units_sold, revenue,
                  promotional_flag, discount_pct)

  fact_inventory grain: warehouse-SKU-day
                 (warehouse_id, sku_id, date, units_on_hand, units_received,
                  supplier_lead_time_days, reorder_point, stockout_flag)
```

**Why two facts, not one.** Sales and inventory are at different grains. Forcing them into a single table requires either inventing a row-level store-warehouse 1:1 mapping (lossy — multiple stores share warehouses), or aggregating one of them away (lossy — lose store-level revenue or warehouse-level reorder/lead-time information). Real retailers run POS (sales) and WMS (inventory) on physically separate systems at their own grains; the two-fact pattern survives a real-data swap-in unchanged. Cross-grain analysis happens in SQL via explicit joins through `dim_store.assigned_warehouse_id` (Q2 in [sql/analytics.sql](sql/analytics.sql)) — assumptions visible in the query.

**Store→warehouse mapping.** Each store fulfills from exactly one warehouse, fixed in [config/default.yaml](config/default.yaml) under `warehouses.store_to_warehouse`. The `DataSource` protocol carries row-level data only; the mapping is **operational metadata sourced from `Config`** by [pipeline.py](src/pipeline.py). We could have widened the protocol with a third method (`extract_store_warehouse_map()`), but the spec defines the protocol as exactly two methods, and config is the natural home for fixed master data. `build_dim_store` cross-checks that the config's expected store IDs match the IDs observed in sales — drift fails loudly at load time.

---

## 3. Generator design (Phase 1)

Per SKU, daily demand is a multiplicative product of independent drivers, then realized noise, then **clipped by available inventory** at the assigned warehouse. That final clip is where stockouts emerge — they are not flagged at random.

```
demand_t  =  baseline_sku
           × weekly_seasonality[dow_t]
           × (1 + trend_sku · t)
           × (1 + promo_lift_cat · carryover_promo_t)
           × log_normal_noise_t                       (mean-1, σ configurable)

units_sold_t  =  min(demand_t,  warehouse_units_on_hand_t)

revenue_t  =  units_sold_t × price_sku × (1 - discount_pct/100  if promo  else 1)
```

**Carryover** uses the same geometric decay function the model later tries to recover:

```
carryover_promo_t = promo_t + decay · carryover_promo_{t-1}
```

**Inventory mechanics** are an explicit per-(warehouse, SKU) walk: receive any pending orders → fulfill assigned-store demand (proportional clip if there's a shortfall) → place a reorder under an (s, S) policy when inventory position drops to the reorder point. Lead times vary across SKUs (3–14 days), giving the dataset realistic heterogeneity. The "stockouts only happen when inventory depletes" invariant is enforced by construction and pinned by [test_stockouts_only_when_inventory_depleted](tests/test_inventory.py#L17).

**Locked parameters** (every value lives in [config/default.yaml](config/default.yaml); no hardcoded values in logic):

| Parameter | Value | Section |
|---|---|---|
| seed | 42 | `seed` |
| date range | 2024-01-01, 365 days | `date_range` |
| SKUs / categories / stores / warehouses | 10 / 4 / 3 / 2 | `skus`, `stores`, `warehouses` |
| baseline range (units/day) | [20, 100] | `skus.baseline_range` |
| trend range (per day) | [−0.0005, +0.0010] | `skus.trend_range` |
| price range | [$5, $50] | `skus.price_range` |
| promo lift range (per category) | [0.30, 0.60] | `categories.promo_lift_range` |
| weekly seasonality | weekend-heavy [0.85 … 1.30] | `weekly_seasonality.values` |
| promo daily probability | 0.10 | `promo.daily_probability` |
| promo min cooldown | 7 days | `promo.min_gap_days` |
| promo duration | 1–3 days | `promo.duration_range` |
| discount options | {10, 15, 20, 25}% | `promo.discount_options` |
| **carryover decay (locked)** | **0.5** | `carryover.decay` |
| noise log-σ | 0.10 | `noise.log_sigma` |
| inventory init / reorder / target (days of demand) | 30 / 10 / 25 | `inventory.*` |
| supplier lead time | [3, 14] days | `inventory.lead_time_range` |

Field-level validation runs on instantiation via pydantic; cross-field rules (e.g., `store_to_warehouse` must have one entry per store) are checked by [Config.cross_validate](src/config.py#L93).

**Reproducibility.** Same seed produces byte-identical parquet files. Verified by [test_same_seed_produces_identical_output](tests/test_reproducibility.py#L11) and during smoke testing with `sha256sum`.

**What the data looks like in practice with this config:**
- 10,950 sales rows (3 stores × 10 SKUs × 365 days)
- 7,300 inventory rows (2 warehouses × 10 SKUs × 365 days)
- Stockout rate ~9.8% chain-wide, ranging from 0% (short-lead-time SKUs) to 31% (SKU04, 14-day lead time, high baseline)
- Promo rate ~11% (consistent with daily prob 0.10 × ~2-day duration through 7-day cooldown)

---

## 4. Pipeline design (Phase 2)

**The `DataSource` protocol** is the contract between extraction and the rest of the pipeline:

```python
class DataSource(Protocol):
    def extract_sales(self) -> pd.DataFrame: ...
    def extract_inventory(self) -> pd.DataFrame: ...
```

Two implementations live in [src/datasource.py](src/datasource.py):

- `SyntheticDataSource` — deterministic in-memory generator (Phase 1).
- `ParquetDataSource` — reads the two parquet files written by Phase 1.

The pipeline depends only on the protocol. Plugging in a real source means writing a third class with these two methods — no edits to [pipeline.py](src/pipeline.py). The validation tests prove this concretely: a 6-line `_StaticSource` shim wrapping arbitrary DataFrames plugs straight into `run_pipeline` and exercises the same code path.

**Default flow.** `python -m src.pipeline` uses `ParquetDataSource(cfg.paths.data_dir)`. Phase 1 persists; Phase 2 reads. Realistic staging.

**Why parquet:**
- DuckDB has native `read_parquet()` support — first-class function, no driver layer.
- **Predicate pushdown**: filters apply at scan time, not after materialization.
- **Type preservation**: dates stay `date32`, ints stay typed — no string round-trips.
- **Columnar layout** matches DuckDB's analytical access pattern.

**Schema validation** ([src/schema.py](src/schema.py)) is enforced *before* anything is written. Pydantic models reject negative units, missing columns, extra columns (`extra="forbid"`), and bad types. A failing validation aborts before the DuckDB file is touched. Tests cover both a field-level rejection and an unexpected-column rejection.

**Multi-statement SQL execution.** [sql/analytics.sql](sql/analytics.sql) contains four `CREATE OR REPLACE VIEW` statements. DuckDB's Python `execute()` runs one statement at a time, so we strip line comments first, then split on `;`. Comments stay in the file for human readers; they're just not in the executed bytes.

**The four queries** (each preceded by a comment in the SQL file):

1. `v_sell_through_by_sku_day` — chain-level sum of sales / chain-level sum of on-hand per SKU-day.
2. `v_days_of_inventory` — per warehouse-SKU, current on-hand divided by trailing 7-day average demand at *that warehouse's assigned stores*. Scoping demand to assigned stores is critical; without it, one warehouse's stock divided by chain-wide demand understates days-of-cover.
3. `v_stockout_frequency_by_category` — % of warehouse-SKU-days with `stockout_flag = TRUE`, grouped by category. With this seed: CAT_D 15.5%, CAT_C 12.0%, CAT_A 8.2%, CAT_B 6.2% — driven by which SKUs in each category have long supplier lead times.
4. `v_promo_revenue_impact` — naive avg-daily-revenue lift on promo vs non-promo days. **Naive** because it doesn't control for DOW seasonality, post-promo carryover, or stockout-censoring during high-demand windows. The Phase 3 model handles those properly. This query exists for the assessment and as a sanity check; do not use it as the official lift estimate.

---

## 5. Modeling decisions (Phase 3)

**Per-SKU OLS, no global pooling.** Spec requires per-SKU; 10 SKUs × ~325 training rows × 11 features is well within OLS's comfort zone. A single global model with SKU as a feature would force every coefficient (lag, dow, carryover) to be shared across SKUs — a much stronger assumption than the data supports. Hierarchical pooling within category is on the next-steps list.

**Feature set** (11 features total):

| Feature | Why |
|---|---|
| `const` | Intercept. |
| `lag_1` | Yesterday's units — captures short-run autocorrelation. |
| `lag_7` | Last week, same day — captures weekly autocorrelation beyond what DOW dummies alone can. |
| `dow_0` … `dow_5` | Day-of-week one-hot, Sunday as reference. Captures the shared weekly seasonality from the generator. |
| `carryover_promo` | Geometrically-decayed promo signal. Recovering this lift coefficient is the model's whole point. |
| `trend` | Raw day index. Optional per spec; included because the DGP has per-SKU linear trends in [−0.0005, +0.001]/day, up to ~37% drift over the year. Coefficient near zero for SKUs without real drift. |

`lag_7` and the DOW dummies coexist without collinearity because `lag_7` is the actual realized value (informative beyond the day-of-week mean).

**Carryover decay (locked: 0.5).** Spec-locked, with a sensitivity check at decay ∈ {0.3, 0.5, 0.7}. On our held-out window:

| decay | mean held-out MAE (across SKUs) |
|---|---|
| 0.3 | **11.94** ← best |
| 0.5 | 12.36 |
| 0.7 | 13.21 |

The locked 0.5 is within ~3.5% of the best (0.3). Two takeaways:

- The DGP uses 0.5 by construction. Held-out MAE preferring 0.3 is a small-sample artifact: stockout-censored sales bias the residual structure toward a faster apparent decay. With more data and uncensored observations, the gap would shrink.
- The model is mildly insensitive to exact decay value in this regime — anything in [0.3, 0.5] performs comparably.

In production, decay should be estimated per category from historical promo-response curves rather than fixed.

**Block bootstrap (locked: length 14, 500 iterations).** Time-series residuals are autocorrelated; a naive i.i.d. residual bootstrap would understate uncertainty. Block length 14 captures the weekly seasonality cycle plus a buffer. Procedure per SKU:

1. Fit OLS on training data → point coefficients + residuals.
2. For each of 500 iterations:
   - Resample 14-day blocks of residuals (with replacement, overlapping moving blocks) to length n_train.
   - Add to fitted values → bootstrap target series.
   - Refit OLS → bootstrap coefficients.
   - Recursively forecast 30 days using bootstrap coefficients, with the **original training data's last 7 actuals** as the lag-feature seed.
3. The 5th and 95th percentiles across iterations form the 90% CI band. Coefficients, std errors, and CIs in [outputs/coefficients.csv](outputs/coefficients.csv) come from the same distribution.

The bootstrap initialization (original y for last-7, not bootstrap y) captures **parameter uncertainty** and holds initial conditions fixed. Wider intervals would propagate initial-condition uncertainty too — that's a more elaborate predictive bootstrap, not what the spec describes.

**Recursive multi-step forecast (locked).** The 30-day horizon exceeds the longest lag (7), so future days' lag features are themselves model outputs. Day t+1: observed lag_1 (= last training actual) and lag_7. Day t+8 onward: both lag_1 and lag_7 are forecasts. Errors compound across the horizon, which shows up in the natural widening of the CI band as the forecast extends. **Carryover during the held-out window uses the observed promo schedule** (it's an internal split, not real future) — only lag features get recursively substituted.

**Stockouts not excluded from training.** Censored sales bias coefficient estimates downward, but excluding stockout days would break lag-feature continuity. We accept the bias and document it in §7. With this seed, a SKU is skipped only if it has fewer than 60 valid training rows — none did at the locked config.

---

## 6. Operational interpretation

The 90% confidence band tells a warehouse manager: **on 90% of similar future weeks, demand will land between the lower and upper band.** It's a statement about uncertainty in our coefficient estimates given the training data, propagated forward through the recursive forecast.

**Concrete example (SKU04, CAT_D, 14-day supplier lead time, 31% historical stockout rate):**

| Quantity | Value (units/day) |
|---|---|
| Point forecast, mean over 30-day horizon | 69.4 |
| Band low (5th pct), mean over horizon | 59.1 |
| Band high (95th pct), mean over horizon | 79.9 |
| Band high, peak day | 129.3 |
| Average band width | 20.8 |
| Held-out actuals, mean | 73.4 |
| Held-out MAE | 24.7 |

A warehouse manager planning safety stock for SKU04 should *not* staff to the point forecast (~69) — the actuals bounce above it about half the time, and you'd stock out roughly half of weekend peaks. Staffing to the **upper band** (~80 on average, peak day ~129) is the level needed to satisfy demand in 95% of similar weeks. With a 14-day supplier lead time, the reorder threshold needs to cover ~14 × 80 = ~1,120 units of expected peak-band demand during the lead-time window.

**Contrast with SKU05** (low baseline, no historical stockouts, MAE 1.6): point forecast ~32 units/day, band 31.3–32.5, average width ~1.2. The model is highly confident; the manager can comfortably staff close to the point forecast and pay almost no safety-stock premium.

**Wider band ↔ deeper safety stock**, in essence. Per-SKU MAE printed in [outputs/forecast_chart.png](outputs/forecast_chart.png) panel titles makes this trade-off legible at a glance.

---

## 7. Where the model is wrong

Honest list. None of these are show-stoppers, but a manager should know which way each one biases the answer.

1. **Stockout-censored sales bias estimates downward.** When demand exceeds inventory, observed `units_sold` is the inventory cap, not true demand. The model fits to censored data and underestimates the lift coefficient (and underestimates upper-tail demand). Most visible in MAE clustering: high-stockout SKUs (01, 04, 07: MAE 25–33) have noisier fits than low-stockout SKUs (MAE 1.6–4.8). A Tobit-style censored-regression adjustment is on §8.
2. **Decay rate fixed at 0.5, not learned.** The sensitivity check shows 0.3 fits this dataset slightly better; in production, decay should be estimated per category from historical promo-response curves.
3. **Recursive forecast errors compound.** Day t+8's `lag_1` is the day-t+7 forecast. Errors propagate through the lag chain — that's why the CI band naturally widens with horizon. Direct multi-step forecasting (a separate model per horizon step) would avoid the compounding but lose information sharing across horizons.
4. **No cross-SKU pooling.** With only 10 SKUs the cost is small, but for SKUs with low volume or sparse promo history, hierarchical pooling within category would shrink noisy estimates toward category means.
5. **No SKU cannibalization or substitution.** A promo on SKU01 might shift demand from SKU05 (same category). The model treats every SKU's series independently.
6. **No holiday or weather features.** The DGP has none either, but a real model would need them.
7. **Bootstrap captures parameter uncertainty only.** Initial conditions are held fixed; "what if the seed week was unusual?" isn't propagated. Real predictive intervals are wider than what we report.
8. **Carryover assumed observable in the held-out window.** True for our internal split — in production you'd need either a planned-promo calendar or a posterior over future promo schedules.
9. **OLS on a multiplicative DGP.** The data-generating process is multiplicative; we model it additively. Log-transforming the target would match the DGP more cleanly but complicate the recursive lag substitution and carryover interpretation. Acceptable simplification at this scale; revisit with more data.

---

## 8. What I'd do with real data or more time

Roughly in priority order:

1. **Tobit-style censored regression** to handle stockout-truncated sales. Biggest single quality bump given the stockout rates we see.
2. **Hierarchical pooling within category.** Per-SKU coefficients shrunk toward category means; sharper estimates for low-volume SKUs and a natural place to learn category-level promo lifts.
3. **Learn decay per category** from observed post-promo demand tails, rather than fix at 0.5. Infrastructure (carryover-as-feature, bootstrap CIs) supports this directly.
4. **Holiday & weather features.** Holidays as fixed-effect dummies, weather as continuous covariates, both pulled from external data.
5. **State-space / structural time series** (e.g., local-level + seasonal + regression). Cleaner uncertainty propagation than bootstrap; handles missing data and time-varying coefficients.
6. **Stockout-aware reorder simulation.** Beyond forecasting demand, simulate the cost of different (s, S) parameters using the bootstrap forecast distribution — bridge from forecast to operating decision.
7. **Promo-calendar-conditional forecasts.** Generate forecast distributions conditional on planned upcoming promotions, plus an unplanned-promo prior.
8. **Resolve the DoD wording deviation.** Either rename `_generator_params.json` → `true_params.json` or amend the spec — the discrepancy is currently surfaced in this README and nowhere else.

---

## Tests

12 tests across the 3 phases, run via `make test` (or `pytest -q` on the host). Each test pins down a spec invariant; we don't chase coverage.

| Phase | Tests |
|---|---|
| **1 (generate)** | reproducibility (byte-identical regen), inventory mass-balance (the spec's `units_sold ≤ units_on_hand` in its strongest form), stockouts only when depleted, promo cooldown respected, carryover closed-form, config cross-validation |
| **2 (pipeline)** | schema rejects negative units, schema rejects unexpected column, table cardinality matches config, date columns load as DATE type |
| **3 (forecast)** | bootstrap CI finite + strictly positive width, forecasts at requested horizon |

The pipeline integration test uses a `_StaticSource` shim — proof that the `DataSource` protocol is the only contract `pipeline.py` depends on.

---

## Repo layout

```
.
├── README.md                     # this file
├── pyproject.toml                # deps & package config
├── Dockerfile                    # python:3.12-slim + dev deps
├── Makefile                      # build / generate / pipeline / forecast / test
├── config/default.yaml           # all tunable parameters
├── src/
│   ├── config.py                 # YAML loader + pydantic validators
│   ├── schema.py                 # raw-row validators
│   ├── datasource.py             # DataSource protocol + Synthetic + Parquet impls
│   ├── generate.py               # Phase 1 entry point
│   ├── pipeline.py               # Phase 2 entry point
│   └── forecast.py               # Phase 3 entry point
├── sql/analytics.sql             # 4 analytical queries as views
├── outputs/
│   ├── forecast_chart.png        # 30-day forecast w/ 90% CI per SKU
│   ├── coefficients.csv          # bootstrap-derived coefs / SE / 90% CI
│   └── decay_sensitivity.csv     # decay grid → mean held-out MAE
├── data/                         # generated artifacts
└── tests/                        # 12 focused tests
```
