"""Phase 2C independent verification: reconciliation invariants, true query benchmarks, and train-only EDA view."""

from __future__ import annotations

import json
import logging
import statistics
import subprocess
import sys
import time
from typing import Any

import duckdb
import polars as pl

from optidemand.data.config import DataPipelineConfig
from optidemand.utils.resources import ResourceMonitor, compute_safe_budget

logger = logging.getLogger("optidemand.data.phase2c")

TRAIN_END_D = 1913
HOLDOUT_START_D = 1914
HOLDOUT_END_D = 1941
ROLLING_FOLDS = (
    ("fold_1", 1802, 1829),
    ("fold_2", 1830, 1857),
    ("fold_3", 1858, 1885),
    ("fold_4", 1886, 1913),
)


def _summarize_times(samples: list[float]) -> dict[str, Any]:
    s = sorted(samples)
    out: dict[str, Any] = {
        "n": len(s),
        "samples_sec": [round(x, 5) for x in s],
        "median_sec": round(statistics.median(s), 5),
        "min_sec": round(s[0], 5),
        "max_sec": round(s[-1], 5),
    }
    if len(s) >= 20:
        idx = min(len(s) - 1, int(0.95 * (len(s) - 1)))
        out["p95_sec"] = round(s[idx], 5)
    return out


def verify_reconciliation_ledger(cfg: DataPipelineConfig) -> dict[str, Any]:
    """Run strict SQL assertions reconciling every count relationship across the full M5 Parquet lake."""
    sales_glob = (cfg.dataset.sales_parquet_dir / "*" / "*.parquet").as_posix()
    dim_cal = cfg.dataset.dim_calendar_parquet.as_posix()
    dim_items = cfg.dataset.dim_items_parquet.as_posix()
    dim_stores = cfg.dataset.dim_stores_parquet.as_posix()
    prices_pq = cfg.dataset.sell_prices_parquet.as_posix()

    con = duckdb.connect(":memory:")
    try:
        con.execute("SET threads = 4")
        con.execute(
            f"CREATE VIEW sales AS SELECT * FROM read_parquet('{sales_glob}', hive_partitioning=true)"
        )
        con.execute(f"CREATE VIEW dim_cal AS SELECT * FROM read_parquet('{dim_cal}')")
        con.execute(f"CREATE VIEW dim_items AS SELECT * FROM read_parquet('{dim_items}')")
        con.execute(f"CREATE VIEW dim_stores AS SELECT * FROM read_parquet('{dim_stores}')")
        con.execute(f"CREATE VIEW prices AS SELECT * FROM read_parquet('{prices_pq}')")

        # 1. Exact global counts
        g = con.execute(
            f"""
            WITH first_price AS (
                SELECT store_idx, item_idx, MIN(d_num) AS launch_d_price
                FROM sales
                WHERE NOT is_pre_launch_price
                GROUP BY store_idx, item_idx
            ),
            first_sale AS (
                SELECT store_idx, item_idx, MIN(d_num) AS launch_d_sale
                FROM sales
                WHERE sales > 0
                GROUP BY store_idx, item_idx
            )
            SELECT
                COUNT(*) AS source_obs,
                SUM(CASE WHEN s.sales IS NULL THEN 1 ELSE 0 END) AS null_sales,
                SUM(CASE WHEN s.sales < 0 THEN 1 ELSE 0 END) AS neg_sales,
                SUM(CASE WHEN s.sales = 0 THEN 1 ELSE 0 END) AS zero_sales_all,
                SUM(CASE WHEN s.is_pre_launch_price THEN 1 ELSE 0 END) AS pre_launch_price,
                SUM(CASE WHEN NOT s.is_pre_launch_price THEN 1 ELSE 0 END) AS active_post_launch_price,
                SUM(CASE WHEN s.is_pre_launch_first_sale THEN 1 ELSE 0 END) AS pre_launch_first_sale,
                SUM(CASE WHEN NOT s.is_pre_launch_first_sale THEN 1 ELSE 0 END) AS active_post_launch_first_sale,
                SUM(CASE WHEN s.is_price_missing_post_launch THEN 1 ELSE 0 END) AS post_launch_missing_price,
                SUM(CASE WHEN NOT s.is_pre_launch_price AND s.sales = 0 THEN 1 ELSE 0 END) AS active_zero_sales,
                SUM(CASE WHEN NOT s.is_pre_launch_price AND s.d_num > 56 THEN 1 ELSE 0 END) AS global_lag56_all,
                SUM(CASE WHEN NOT s.is_pre_launch_price AND s.d_num > 56 AND s.d_num <= {TRAIN_END_D} THEN 1 ELSE 0 END) AS global_lag56_train_only,
                SUM(CASE WHEN NOT s.is_pre_launch_price AND s.d_num >= fp.launch_d_price + 56 THEN 1 ELSE 0 END) AS strict_lag56_all,
                SUM(CASE WHEN NOT s.is_pre_launch_price AND s.d_num >= fp.launch_d_price + 56 AND s.d_num <= {TRAIN_END_D} THEN 1 ELSE 0 END) AS strict_lag56_train_only,
                SUM(CASE WHEN NOT s.is_pre_launch_price AND s.d_num <= {TRAIN_END_D} THEN 1 ELSE 0 END) AS active_train_period,
                SUM(CASE WHEN s.d_num <= {TRAIN_END_D} THEN 1 ELSE 0 END) AS source_train_period,
                SUM(CASE WHEN s.d_num >= {HOLDOUT_START_D} AND s.d_num <= {HOLDOUT_END_D} THEN 1 ELSE 0 END) AS source_holdout,
                SUM(CASE WHEN NOT s.is_pre_launch_price AND s.d_num >= {HOLDOUT_START_D} AND s.d_num <= {HOLDOUT_END_D} THEN 1 ELSE 0 END) AS active_holdout,
                SUM(CASE WHEN fp.launch_d_price > fs.launch_d_sale THEN 1 ELSE 0 END) AS sales_before_first_price_rows,
                SUM(CASE WHEN NOT s.is_pre_launch_price AND s.d_num <= {TRAIN_END_D} AND (s.d_num - fp.launch_d_price) < 7 THEN 1 ELSE 0 END) AS cold_start_lt7_train,
                SUM(CASE WHEN NOT s.is_pre_launch_price AND s.d_num <= {TRAIN_END_D} AND (s.d_num - fp.launch_d_price) BETWEEN 7 AND 55 THEN 1 ELSE 0 END) AS short_hist_7_55_train,
                SUM(CASE WHEN NOT s.is_pre_launch_price AND s.d_num <= {TRAIN_END_D} AND (s.d_num - fp.launch_d_price) >= 56 THEN 1 ELSE 0 END) AS mature_ge56_train
            FROM sales s
            INNER JOIN first_price fp ON s.store_idx = fp.store_idx AND s.item_idx = fp.item_idx
            INNER JOIN first_sale fs ON s.store_idx = fs.store_idx AND s.item_idx = fs.item_idx
            """
        ).fetchone()

        # Verify fold observation counts strictly inside d_1..d_1913
        fold_counts: dict[str, dict[str, int]] = {}
        for name, start_d, end_d in ROLLING_FOLDS:
            row = con.execute(
                f"""
                SELECT
                    COUNT(*) AS source_rows,
                    SUM(CASE WHEN NOT is_pre_launch_price THEN 1 ELSE 0 END) AS active_rows,
                    COUNT(DISTINCT (CAST(store_idx AS INTEGER) * 10000 + CAST(item_idx AS INTEGER))) AS series_count
                FROM sales
                WHERE d_num BETWEEN {start_d} AND {end_d}
                """
            ).fetchone()
            fold_counts[name] = {
                "start_d": start_d,
                "end_d": end_d,
                "source_rows": int(row[0]),
                "active_rows": int(row[1]),
                "series_count": int(row[2]),
            }

        # Check how many series have first_price AFTER first_sale (sanity check on price-listing proxy)
        price_vs_sale_series = con.execute(
            """
            WITH fp AS (
                SELECT store_idx, item_idx, MIN(d_num) AS lp FROM sales WHERE NOT is_pre_launch_price GROUP BY 1, 2
            ),
            fs AS (
                SELECT store_idx, item_idx, MIN(d_num) AS ls FROM sales WHERE sales > 0 GROUP BY 1, 2
            )
            SELECT
                COUNT(*) AS total_series,
                SUM(CASE WHEN lp < ls THEN 1 ELSE 0 END) AS price_before_sale,
                SUM(CASE WHEN lp = ls THEN 1 ELSE 0 END) AS price_same_day_as_sale,
                SUM(CASE WHEN lp > ls THEN 1 ELSE 0 END) AS price_after_sale,
                MIN(ls - lp) AS min_lag_days,
                MEDIAN(ls - lp) AS median_lag_days,
                MAX(ls - lp) AS max_lag_days
            FROM fp JOIN fs USING (store_idx, item_idx)
            """
        ).fetchone()
    finally:
        con.close()

    ledger = {
        "source_observations": int(g[0]),
        "null_sales": int(g[1]),
        "negative_sales": int(g[2]),
        "zero_sales_all": int(g[3]),
        "pre_launch_by_first_price": int(g[4]),
        "active_post_launch_by_first_price": int(g[5]),
        "pre_launch_by_first_sale": int(g[6]),
        "active_post_launch_by_first_sale": int(g[7]),
        "post_launch_missing_price": int(g[8]),
        "active_zero_sales": int(g[9]),
        "global_lag56_all": int(g[10]),
        "global_lag56_train_only_d1_1913": int(g[11]),
        "strict_lag56_all": int(g[12]),
        "strict_lag56_train_only_d1_1913": int(g[13]),
        "active_train_period_d1_1913": int(g[14]),
        "source_train_period_d1_1913": int(g[15]),
        "source_holdout_d1914_1941": int(g[16]),
        "active_holdout_d1914_1941": int(g[17]),
        "sales_before_first_price_rows": int(g[18]),
        "cold_start_lt7_train": int(g[19]),
        "short_history_7_55_train": int(g[20]),
        "mature_ge56_train": int(g[21]),
        "price_vs_first_sale_series": {
            "total_series": int(price_vs_sale_series[0]),
            "price_before_sale": int(price_vs_sale_series[1]),
            "price_same_day_as_sale": int(price_vs_sale_series[2]),
            "price_after_sale": int(price_vs_sale_series[3]),
            "min_days_sale_minus_price": int(price_vs_sale_series[4]),
            "median_days_sale_minus_price": float(price_vs_sale_series[5]),
            "max_days_sale_minus_price": int(price_vs_sale_series[6]),
        },
        "rolling_folds": fold_counts,
        "proxy_disclosure": (
            "First observed sell_price week is a proxy for store-SKU listing availability, NOT "
            "independently confirmed product launch date or continuous on-shelf inventory availability."
        ),
    }

    # Automated invariants (fail loudly if any count drifts!)
    assert ledger["source_observations"] == 59_181_090
    assert ledger["null_sales"] == 0 and ledger["negative_sales"] == 0
    assert ledger["post_launch_missing_price"] == 0
    assert ledger["pre_launch_by_first_price"] + ledger["active_post_launch_by_first_price"] == ledger["source_observations"]
    assert ledger["pre_launch_by_first_sale"] + ledger["active_post_launch_by_first_sale"] == ledger["source_observations"]
    assert ledger["source_train_period_d1_1913"] + ledger["source_holdout_d1914_1941"] == ledger["source_observations"]
    assert ledger["active_train_period_d1_1913"] + ledger["active_holdout_d1914_1941"] == ledger["active_post_launch_by_first_price"]
    assert ledger["strict_lag56_all"] == ledger["strict_lag56_train_only_d1_1913"] + ledger["active_holdout_d1914_1941"]
    assert (
        ledger["cold_start_lt7_train"]
        + ledger["short_history_7_55_train"]
        + ledger["mature_ge56_train"]
        == ledger["active_train_period_d1_1913"]
    )
    assert ledger["mature_ge56_train"] == ledger["strict_lag56_train_only_d1_1913"]
    assert ledger["strict_lag56_train_only_d1_1913"] <= ledger["global_lag56_train_only_d1_1913"]
    assert ledger["price_vs_first_sale_series"]["price_after_sale"] == 0

    # Codex Review 002 fixes: assert per-series daily continuity & rolling fold invariants
    con2 = duckdb.connect(":memory:")
    try:
        cont = con2.execute(
            f"""
            SELECT COUNT(*) FROM (
                SELECT store_idx, item_idx, COUNT(*) AS n, MIN(d_num) AS lo, MAX(d_num) AS hi
                FROM read_parquet('{sales_glob}', hive_partitioning=true)
                GROUP BY store_idx, item_idx
                HAVING n <> 1941 OR lo <> 1 OR hi <> 1941
            )
            """
        ).fetchone()[0]
        assert int(cont) == 0, f"Found {cont} series violating uninterrupted d_1..d_1941 daily continuity!"
    finally:
        con2.close()

    ledger["per_series_daily_continuity_violations"] = 0
    prev_end = None
    for name, start_d, end_d in ROLLING_FOLDS:
        fc = ledger["rolling_folds"][name]
        assert end_d - start_d + 1 == 28, f"{name} is not 28 days"
        assert end_d <= TRAIN_END_D, f"{name} overlaps holdout!"
        assert fc["source_rows"] == 30_490 * 28, f"{name} unexpected row count"
        assert fc["series_count"] == 30_490, f"{name} missing series"
        assert fc["active_rows"] <= fc["source_rows"]
        if prev_end is not None:
            assert start_d == prev_end + 1, f"{name} not contiguous with previous fold"
        prev_end = end_d
    assert prev_end == TRAIN_END_D, "Last rolling fold must end at d_1913"
    return ledger


def build_train_only_eda_view(cfg: DataPipelineConfig) -> dict[str, Any]:
    """Generate a strictly training-only (d_1..d_1913) analytical view for all modeling decisions."""
    sales_glob = (cfg.dataset.sales_parquet_dir / "*" / "*.parquet").as_posix()
    dim_cal = cfg.dataset.dim_calendar_parquet.as_posix()
    dim_items = cfg.dataset.dim_items_parquet.as_posix()
    dim_stores = cfg.dataset.dim_stores_parquet.as_posix()

    con = duckdb.connect(":memory:")
    try:
        con.execute("SET threads = 4")
        con.execute(
            f"CREATE VIEW sales AS SELECT * FROM read_parquet('{sales_glob}', hive_partitioning=true) "
            f"WHERE d_num <= {TRAIN_END_D}"
        )
        con.execute(f"CREATE VIEW dim_cal AS SELECT * FROM read_parquet('{dim_cal}')")
        con.execute(f"CREATE VIEW dim_items AS SELECT * FROM read_parquet('{dim_items}')")
        con.execute(f"CREATE VIEW dim_stores AS SELECT * FROM read_parquet('{dim_stores}')")

        summary = con.execute(
            """
            SELECT
                MIN(d_num), MAX(d_num), MIN(date), MAX(date),
                COUNT(*) AS rows_all,
                SUM(CASE WHEN NOT is_pre_launch_price THEN 1 ELSE 0 END) AS rows_active,
                AVG(CASE WHEN NOT is_pre_launch_price THEN sales END) AS mean_sales_active,
                AVG(CASE WHEN NOT is_pre_launch_price THEN CAST(is_zero_sales AS DOUBLE) END) AS zero_rate_active,
                AVG(CASE WHEN NOT is_pre_launch_price THEN sell_price END) AS mean_price_active,
                SUM(sales) AS total_units_train
            FROM sales
            """
        ).fetchone()

        sb_train = con.execute(
            """
            WITH per_series AS (
                SELECT
                    store_idx, item_idx,
                    COUNT(*) AS active_days,
                    SUM(CASE WHEN sales > 0 THEN 1 ELSE 0 END) AS nz_days,
                    AVG(CASE WHEN sales > 0 THEN CAST(sales AS DOUBLE) END) AS mean_nz,
                    STDDEV_SAMP(CASE WHEN sales > 0 THEN CAST(sales AS DOUBLE) END) AS std_nz,
                    SUM(sales) AS total_sales
                FROM sales
                WHERE NOT is_pre_launch_price
                GROUP BY store_idx, item_idx
            )
            SELECT
                CASE
                    WHEN nz_days = 0 THEN 'No Sales'
                    WHEN (CAST(active_days AS DOUBLE) / nz_days) < 1.32
                         AND COALESCE(POWER(std_nz / NULLIF(mean_nz, 0), 2), 0.0) < 0.49 THEN 'Smooth'
                    WHEN (CAST(active_days AS DOUBLE) / nz_days) < 1.32
                         AND COALESCE(POWER(std_nz / NULLIF(mean_nz, 0), 2), 0.0) >= 0.49 THEN 'Erratic'
                    WHEN (CAST(active_days AS DOUBLE) / nz_days) >= 1.32
                         AND COALESCE(POWER(std_nz / NULLIF(mean_nz, 0), 2), 0.0) < 0.49 THEN 'Intermittent'
                    ELSE 'Lumpy'
                END AS demand_class,
                COUNT(*) AS series_count,
                SUM(total_sales) AS total_units
            FROM per_series
            GROUP BY 1
            ORDER BY 2 DESC
            """
        ).fetchall()

        store_train = con.execute(
            """
            SELECT st.store_id, st.state_id,
                   SUM(CASE WHEN NOT s.is_pre_launch_price THEN 1 ELSE 0 END) AS active_rows,
                   SUM(s.sales) AS total_units,
                   AVG(CASE WHEN NOT s.is_pre_launch_price THEN s.sales END) AS mean_sales_active
            FROM sales s JOIN dim_stores st ON s.store_idx = st.store_idx
            GROUP BY 1, 2 ORDER BY 1
            """
        ).fetchall()
    finally:
        con.close()

    view = {
        "scope": f"STRICT TRAINING-ONLY VIEW (d_1..d_{TRAIN_END_D}); final 28d holdout d_{HOLDOUT_START_D}..d_{HOLDOUT_END_D} excluded.",
        "prior_exposure_disclosure": (
            "Descriptive full-period EDA (d_1..d_1941) was generated in Phase 2B Checkpoint 1 for data integrity checks. "
            "No feature formulas, hyperparameters, or model selections use d_1914..d_1941; the final holdout is locked "
            "until post-Gate-2 final evaluation."
        ),
        "d_min": int(summary[0]),
        "d_max": int(summary[1]),
        "date_min": str(summary[2]),
        "date_max": str(summary[3]),
        "source_rows": int(summary[4]),
        "active_rows": int(summary[5]),
        "mean_sales_active": round(float(summary[6]), 4),
        "zero_rate_active": round(float(summary[7]), 4),
        "mean_price_active": round(float(summary[8]), 4),
        "total_units_train": int(summary[9]),
        "demand_classes_train_only": [
            {"demand_class": r[0], "series_count": int(r[1]), "total_units": int(r[2])}
            for r in sb_train
        ],
        "stores_train_only": [
            {
                "store_id": r[0],
                "state_id": r[1],
                "active_rows": int(r[2]),
                "total_units": int(r[3]),
                "mean_sales_active": round(float(r[4]), 4),
            }
            for r in store_train
        ],
    }
    out_path = cfg.eda.output_dir / "m5_train_only_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(view, indent=2), encoding="utf-8")
    return view


def run_benchmark_audit(cfg: DataPipelineConfig, repeats: int = 7) -> dict[str, Any]:
    """Benchmark metadata COUNT vs real scans, joins, and CA_1 feature transforms with EXPLAIN plans."""
    budget = compute_safe_budget(
        cfg.dataset.processed_dir,
        min_free_ram_gb=cfg.resources.min_free_ram_gb,
        min_free_disk_gb=cfg.resources.min_free_disk_gb,
        max_duckdb_memory_gb=cfg.resources.max_duckdb_memory_gb,
        duckdb_ram_fraction=cfg.resources.duckdb_ram_fraction,
        max_threads=cfg.resources.max_threads,
    )
    sales_glob = (cfg.dataset.sales_parquet_dir / "*" / "*.parquet").as_posix()
    dim_cal = cfg.dataset.dim_calendar_parquet.as_posix()
    dim_items = cfg.dataset.dim_items_parquet.as_posix()
    dim_stores = cfg.dataset.dim_stores_parquet.as_posix()
    prices_pq = cfg.dataset.sell_prices_parquet.as_posix()

    queries = {
        "metadata_count_star": "SELECT COUNT(*) FROM sales",
        "sales_sum_column_scan": "SELECT SUM(sales) FROM sales",
        "multi_col_agg": (
            "SELECT COUNT(*), SUM(sales), AVG(sales), AVG(sell_price), "
            "SUM(CASE WHEN NOT is_pre_launch_price AND is_zero_sales THEN 1 ELSE 0 END) "
            "FROM sales"
        ),
        "filtered_store_post_launch": (
            "SELECT d_num, SUM(sales), AVG(sell_price) FROM sales "
            "WHERE store_id = 'CA_1' AND NOT is_pre_launch_price AND d_num <= 1913 GROUP BY d_num"
        ),
        "groupby_store_item_full": (
            "SELECT store_idx, item_idx, SUM(sales), AVG(sales) FROM sales "
            "WHERE NOT is_pre_launch_price GROUP BY store_idx, item_idx"
        ),
        "calendar_price_join_full": (
            "SELECT c.year, c.month, st.state_id, SUM(s.sales), AVG(p.sell_price) "
            "FROM sales s "
            "JOIN dim_cal c ON s.d_num = c.d_num "
            "JOIN dim_stores st ON s.store_idx = st.store_idx "
            "JOIN dim_items i ON s.item_idx = i.item_idx "
            "LEFT JOIN prices p ON s.store_idx = p.store_idx AND s.item_idx = p.item_idx AND c.wm_yr_wk = p.wm_yr_wk "
            "WHERE NOT s.is_pre_launch_price "
            "GROUP BY c.year, c.month, st.state_id"
        ),
        "feature_transform_ca1_lags_rolling": (
            "SELECT item_idx, d_num, sales, "
            "LAG(sales, 7) OVER w AS lag_7, "
            "LAG(sales, 28) OVER w AS lag_28, "
            "AVG(sales) OVER (PARTITION BY item_idx ORDER BY d_num ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING) AS rm_28, "
            "STDDEV_SAMP(sales) OVER (PARTITION BY item_idx ORDER BY d_num ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING) AS rstd_28 "
            "FROM sales "
            "WHERE store_id = 'CA_1' AND d_num <= 1913 "
            "WINDOW w AS (PARTITION BY item_idx ORDER BY d_num)"
        ),
    }

    timings: dict[str, Any] = {}
    plans: dict[str, str] = {}
    with ResourceMonitor("phase2c_benchmark_audit", sample_interval_sec=0.2) as mon:
        con = duckdb.connect(":memory:")
        try:
            con.execute(f"SET threads = {min(4, budget.threads)}")
            con.execute(f"SET memory_limit = '{budget.duckdb_memory_limit_gb}GB'")
            con.execute(
                f"CREATE VIEW sales AS SELECT * FROM read_parquet('{sales_glob}', hive_partitioning=true)"
            )
            con.execute(f"CREATE VIEW dim_cal AS SELECT * FROM read_parquet('{dim_cal}')")
            con.execute(f"CREATE VIEW dim_items AS SELECT * FROM read_parquet('{dim_items}')")
            con.execute(f"CREATE VIEW dim_stores AS SELECT * FROM read_parquet('{dim_stores}')")
            con.execute(f"CREATE VIEW prices AS SELECT * FROM read_parquet('{prices_pq}')")

            # Warm-up pass (explicitly separated!)
            for name, sql in queries.items():
                if name == "feature_transform_ca1_lags_rolling":
                    con.execute(f"SELECT COUNT(*) FROM ({sql})").fetchall()
                else:
                    con.execute(sql).fetchall()

            for name, sql in queries.items():
                # Record EXPLAIN plan once
                plan_rows = con.execute(f"EXPLAIN {sql}").fetchall()
                plans[name] = "\n".join(str(r[1]) for r in plan_rows)[:2500]
                run_sql = f"SELECT COUNT(*) FROM ({sql})" if name == "feature_transform_ca1_lags_rolling" else sql
                samples = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    con.execute(run_sql).fetchall()
                    samples.append(time.perf_counter() - t0)
                timings[name] = _summarize_times(samples)
        finally:
            con.close()

        # Polars warm lazy multi-col vs metadata count
        pl_sum_samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            (
                pl.scan_parquet(str(cfg.dataset.sales_parquet_dir / "*" / "*.parquet"), hive_partitioning=True)
                .select(pl.col("sales").cast(pl.Int64).sum())
                .collect()
            )
            pl_sum_samples.append(time.perf_counter() - t0)
        timings["polars_sales_sum_column_scan"] = _summarize_times(pl_sum_samples)

        # Fresh cold-process subprocess timing (Python startup + import duckdb + sales SUM scan)
        cold_code = (
            "import time, duckdb; t0=time.perf_counter(); "
            "c=duckdb.connect(':memory:'); c.execute('SET threads=4'); "
            f"r=c.execute(\"SELECT SUM(sales) FROM read_parquet('{sales_glob}', hive_partitioning=true)\").fetchone()[0]; "
            "print(f'{time.perf_counter()-t0:.5f}|{r}')"
        )
        cold_samples = []
        for _ in range(3):
            t_wall = time.perf_counter()
            out = subprocess.check_output([sys.executable, "-c", cold_code], text=True).strip()
            wall = time.perf_counter() - t_wall
            inner_s, total_u = out.split("|")
            assert int(total_u) == 66_927_173
            cold_samples.append({"process_wall_sec": round(wall, 4), "duckdb_inner_sec": float(inner_s)})

        mon.set_work_counts(processed_rows=59_181_090 * len(queries))

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cache_note": (
            "In-process repeated timings represent WARM OS filesystem cache (not cold disk reads). "
            "Cold-process subprocess measurements capture fresh Python + DuckDB startup + query execution."
        ),
        "duckdb_threads": min(4, budget.threads),
        "warm_timings": timings,
        "cold_subprocess_sales_sum": cold_samples,
        "explain_plans": plans,
        "resource_metrics": mon.metrics.to_dict(),
    }
    out_path = cfg.benchmarks_dir / "phase2c_benchmark_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
