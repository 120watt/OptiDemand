# OptiDemand Data Dictionary

## 1. Official M5 Forecasting Research Dataset (`data/processed/m5/`, read-only)

| Table / Field | Description | Scope / Caveat |
|---|---|---|
| `store_id` | Walmart store identifier (10 stores across CA, TX, WI) | Categorical |
| `item_id` | Product identifier (3,049 unique items; `30,490` store-item series) | Categorical |
| `d_num` | Integer calendar day index (`1..1941`, `2011-01-29`..`2016-05-22`) | Contiguous daily panel (`59,181,090` raw observations) |
| `sales` | Recorded unit sales for `(store_id, item_id, d_num)` | Zero sales do **not** confirm stockouts (no on-hand stock data) |
| `sell_price` | Weekly retail selling price (`float32`, missing pre-launch) | Retail selling price, **not** wholesale procurement cost |
| `is_pre_launch_price` | Indicator before first observed positive listing price | Proxy for listing availability; not confirmed product launch |
| `is_active_post_launch` | Post-listing observations (`46,881,677` rows) | Excludes pre-launch zeros |
| `is_lag56_eligible_pre_holdout` | Strict lag-56 pre-holdout rows (`44,320,517` rows) | Strict subset excluding first 56 days and holdout `d_1914..d_1941` |

## 2. Custom Uploaded Dataset Canonical Schema (`canonical.parquet`)

| Canonical Field | Auto-Detect Aliases | Required | Type | Notes |
|---|---|---|---|---|
| `date` | `date` | Yes | `datetime64[ns]` | Strictly parsed ISO dates (`1900–2200`; RC2 Codex A enforces string-read preservation against numeric date coercion in CSV) |
| `store_id` | `store_id` | Yes | `string` | Non-empty store identifier (RC2 Codex A enforces string-read preservation against leading-zero loss like `"001"`) |
| `item_id` | `item_id` | Yes | `string` | Non-empty item/SKU identifier (preserved as string) |
| `quantity` | `units_sold` | Yes | `float64` | Recorded demand (`>= 0`; negative values rejected) |
| `price` | `unit_price`, `price` | No | `float64` | Non-positive/invalid values stored as `NaN`; fallback to median valid price or `default_retail_price` |
| `promo` | `promo_flag`, `promo` | No | `int8` | Preserved in Parquet/EDA/feature tables; not fed into custom `lgbm_tweedie` |
| `holiday` | `holiday_flag`, `holiday` | No | `int8` | Preserved in Parquet/EDA/feature tables; not fed into custom `lgbm_tweedie` |
| `category` | `category` | No | `string` | Last observed category per `(store_id, item_id)` sorted by date; defaults to `GENERAL` when omitted *(aligned across services in RC2 Codex A)* |
| `region` | `region` | No | `string` | Preserved in Parquet/EDA; defaults to `UNKNOWN` when omitted |

## 3. Missing Calendar Dates vs Observed Zero Sales
- **Observed zero sale:** A row is present for `(store_id, item_id, date)` with `quantity == 0`.
- **Missing calendar date:** No row exists for `(store_id, item_id, date)` inside that series' observed `[min_date, max_date]` span. Stored as `null` in `/series` and masked `False` (`active_wide`) in forecasting panels — **never silently filled with zero**. *(RC2 Codex B enforces missingness handling inside inventory evaluation panels as well.)*
- **Important EDA denominator distinction:**
  - `mean_quantity` = `total_quantity / observed_rows`
  - `avg_daily_total_quantity` = `total_quantity / calendar_span_days` (used for equal-length preceding-window comparisons)
  - `zero_sales_pct` = `observed_zero_rows / observed_rows * 100`
  - `data_coverage_pct` = `observed_rows / expected_series_span_cells * 100` (within-span coverage; RC2 Codex A adds requested-window coverage & matched-assortment comparison metadata)

## 4. Leading SKU Selection Rule
Whenever `store_id` and/or `item_id` are omitted across `/series`, `/inventory/recommend`, `/inventory/monte-carlo`, and `/explain`, OptiDemand deterministically selects the SKU matching the highest **total observed demand** (strictly within the eligible historical slice), breaking ties by `(store_id ASC, item_id ASC)`. `/datasets/{id}/skus` returns the complete **ordered catalog** with server-side search, store/category filtering, and pagination.
