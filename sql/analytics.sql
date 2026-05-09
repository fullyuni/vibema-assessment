-- Phase 2 analytics. Each query is a CREATE OR REPLACE VIEW so the pipeline
-- can SELECT from a stable name and the queries are inspectable in DuckDB
-- after a load. Comments explain what each computes and the assumptions.

-- ------------------------------------------------------------------
-- 1. Daily sell-through rate by SKU
-- ------------------------------------------------------------------
-- units_sold / units_on_hand for each SKU-day, aggregated to chain level.
-- Aggregation choice: sum sales across stores, sum on-hand across
-- warehouses, then divide. This treats the chain as a single inventory
-- pool, which is the simplest reasonable interpretation when stores and
-- warehouses live at different grains. NULLIF guards against the rare
-- day where chain on-hand is zero (would be a same-day full stockout).
CREATE OR REPLACE VIEW v_sell_through_by_sku_day AS
WITH chain_sales AS (
    SELECT sku_id, date, SUM(units_sold) AS chain_units_sold
    FROM fact_sales
    GROUP BY sku_id, date
),
chain_inventory AS (
    SELECT sku_id, date, SUM(units_on_hand) AS chain_units_on_hand
    FROM fact_inventory
    GROUP BY sku_id, date
)
SELECT
    s.sku_id,
    s.date,
    s.chain_units_sold,
    i.chain_units_on_hand,
    CAST(s.chain_units_sold AS DOUBLE)
        / NULLIF(i.chain_units_on_hand, 0) AS sell_through_rate
FROM chain_sales s
JOIN chain_inventory i USING (sku_id, date)
ORDER BY s.sku_id, s.date;

-- ------------------------------------------------------------------
-- 2. Days of inventory remaining by warehouse and SKU
-- ------------------------------------------------------------------
-- For each warehouse-SKU-day: current units_on_hand divided by the
-- trailing 7-day average daily demand at that warehouse's assigned
-- stores. The 7-day window smooths weekly seasonality. Demand is scoped
-- to assigned stores via dim_store.assigned_warehouse_id. Without that
-- scope, one warehouse's stock would be divided by the chain's total
-- demand, understating days-of-cover for warehouses serving only some
-- of the stores.
CREATE OR REPLACE VIEW v_days_of_inventory AS
WITH warehouse_demand AS (
    SELECT
        ds.assigned_warehouse_id AS warehouse_id,
        fs.sku_id,
        fs.date,
        SUM(fs.units_sold) AS daily_demand
    FROM fact_sales fs
    JOIN dim_store ds USING (store_id)
    GROUP BY ds.assigned_warehouse_id, fs.sku_id, fs.date
),
warehouse_demand_7d AS (
    SELECT
        warehouse_id,
        sku_id,
        date,
        AVG(daily_demand) OVER (
            PARTITION BY warehouse_id, sku_id
            ORDER BY date
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ) AS avg_daily_demand_7d
    FROM warehouse_demand
)
SELECT
    fi.warehouse_id,
    fi.sku_id,
    fi.date,
    fi.units_on_hand,
    wd.avg_daily_demand_7d,
    CAST(fi.units_on_hand AS DOUBLE)
        / NULLIF(wd.avg_daily_demand_7d, 0) AS days_of_inventory
FROM fact_inventory fi
JOIN warehouse_demand_7d wd
    USING (warehouse_id, sku_id, date)
ORDER BY fi.warehouse_id, fi.sku_id, fi.date;

-- ------------------------------------------------------------------
-- 3. Stockout frequency by category
-- ------------------------------------------------------------------
-- Percentage of warehouse-SKU-days where stockout_flag was true,
-- grouped by category. Category lives on dim_sku, so we join through it.
CREATE OR REPLACE VIEW v_stockout_frequency_by_category AS
SELECT
    ds.category,
    COUNT(*) AS warehouse_sku_days,
    SUM(CASE WHEN fi.stockout_flag THEN 1 ELSE 0 END) AS stockout_days,
    100.0 * SUM(CASE WHEN fi.stockout_flag THEN 1 ELSE 0 END)
        / COUNT(*) AS stockout_pct
FROM fact_inventory fi
JOIN dim_sku ds USING (sku_id)
GROUP BY ds.category
ORDER BY stockout_pct DESC;

-- ------------------------------------------------------------------
-- 4. Revenue impact of promotional periods vs baseline
-- ------------------------------------------------------------------
-- Average daily revenue per SKU on promo vs non-promo days, with the
-- lift expressed as a percentage. NAIVE COMPARISON: this does not
-- control for day-of-week seasonality, post-promo carryover spillover,
-- or stockout-censoring during high-demand periods. The Phase 3 model
-- handles those properly. This query exists for the assessment and as
-- a sanity check; do not use it as the official lift estimate.
CREATE OR REPLACE VIEW v_promo_revenue_impact AS
WITH sku_day AS (
    SELECT
        sku_id,
        date,
        SUM(revenue) AS daily_revenue,
        MAX(promotional_flag) AS promotional_flag
    FROM fact_sales
    GROUP BY sku_id, date
)
SELECT
    sku_id,
    AVG(CASE WHEN NOT promotional_flag THEN daily_revenue END)
        AS avg_revenue_baseline,
    AVG(CASE WHEN     promotional_flag THEN daily_revenue END)
        AS avg_revenue_promo,
    100.0 * (
        AVG(CASE WHEN     promotional_flag THEN daily_revenue END)
      / NULLIF(AVG(CASE WHEN NOT promotional_flag THEN daily_revenue END), 0)
        - 1.0
    ) AS lift_pct
FROM sku_day
GROUP BY sku_id
ORDER BY sku_id;
