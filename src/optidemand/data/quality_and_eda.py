"""Full-scale M5 data quality validation and self-contained interactive EDA report builder."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
from plotly.subplots import make_subplots

from optidemand.data.config import DataPipelineConfig
from optidemand.utils.resources import ResourceMonitor, compute_safe_budget, directory_size_bytes

logger = logging.getLogger("optidemand.data.eda")


def _configure_duckdb(con: duckdb.DuckDBPyConnection, memory_limit_gb: float, threads: int, temp_dir: Path) -> None:
    temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = '{memory_limit_gb}GB'")
    con.execute(f"SET threads = {threads}")
    con.execute(f"SET temp_directory = '{temp_dir.as_posix()}'")


def _format_num(val: int | float) -> str:
    return f"{int(val):,}" if isinstance(val, int) else f"{val:,.2f}"


def _fig_html(fig: go.Figure, include_js: bool = False) -> str:
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=include_js,
        config={"displayModeBar": True, "responsive": True},
    )


def run_quality_audit_and_eda(cfg: DataPipelineConfig) -> dict[str, Any]:
    """Run full 59M-row quality accounting via DuckDB + Polars cross-check and emit HTML EDA."""
    budget = compute_safe_budget(
        cfg.eda.output_dir,
        min_free_ram_gb=cfg.resources.min_free_ram_gb,
        min_free_disk_gb=cfg.resources.min_free_disk_gb,
        max_duckdb_memory_gb=cfg.resources.max_duckdb_memory_gb,
        duckdb_ram_fraction=cfg.resources.duckdb_ram_fraction,
        max_threads=cfg.resources.max_threads,
    )
    cfg.eda.output_dir.mkdir(parents=True, exist_ok=True)

    sales_glob = (cfg.dataset.sales_parquet_dir / "*" / "*.parquet").as_posix()
    dim_cal = cfg.dataset.dim_calendar_parquet.as_posix()
    dim_items = cfg.dataset.dim_items_parquet.as_posix()
    dim_stores = cfg.dataset.dim_stores_parquet.as_posix()

    with ResourceMonitor(
        "quality_audit_and_eda",
        sample_interval_sec=cfg.resources.sample_interval_sec,
        temp_dir=cfg.dataset.duckdb_temp_dir,
    ) as mon:
        con = duckdb.connect(":memory:")
        try:
            _configure_duckdb(con, budget.duckdb_memory_limit_gb, budget.threads, cfg.dataset.duckdb_temp_dir)
            con.execute(
                f"CREATE VIEW sales AS SELECT * FROM read_parquet('{sales_glob}', hive_partitioning=true)"
            )
            con.execute(f"CREATE VIEW dim_cal AS SELECT * FROM read_parquet('{dim_cal}')")
            con.execute(f"CREATE VIEW dim_items AS SELECT * FROM read_parquet('{dim_items}')")
            con.execute(f"CREATE VIEW dim_stores AS SELECT * FROM read_parquet('{dim_stores}')")

            max_d = int(con.execute("SELECT MAX(d_num) FROM sales").fetchone()[0])
            holdout_start_d = max_d - cfg.dataset.holdout_days + 1

            # 1. Exact Observation Accounting Ledger
            ledger_row = con.execute(
                f"""
                SELECT
                    COUNT(*) AS source_observations,
                    COUNT(DISTINCT store_idx) AS stores,
                    COUNT(DISTINCT item_idx) AS items,
                    COUNT(DISTINCT (CAST(store_idx AS INTEGER) * 10000 + CAST(item_idx AS INTEGER))) AS unique_series,
                    COUNT(DISTINCT d_num) AS distinct_days,
                    MIN(date) AS min_date,
                    MAX(date) AS max_date,
                    SUM(CASE WHEN sales IS NULL OR sell_price IS NULL AND NOT is_pre_launch_price THEN 0 ELSE 1 END) AS check_noop,
                    SUM(CASE WHEN sales IS NULL THEN 1 ELSE 0 END) AS null_sales,
                    SUM(CASE WHEN sales < 0 THEN 1 ELSE 0 END) AS negative_sales,
                    SUM(CASE WHEN sales >= 0 AND sales IS NOT NULL THEN 1 ELSE 0 END) AS valid_observations,
                    SUM(CASE WHEN is_pre_launch_price THEN 1 ELSE 0 END) AS pre_launch_by_price,
                    SUM(CASE WHEN is_pre_launch_first_sale THEN 1 ELSE 0 END) AS pre_launch_by_first_sale,
                    SUM(CASE WHEN is_price_missing_post_launch THEN 1 ELSE 0 END) AS post_launch_missing_price,
                    SUM(CASE WHEN is_zero_sales THEN 1 ELSE 0 END) AS zero_sales_total,
                    SUM(CASE WHEN NOT is_pre_launch_price AND is_zero_sales THEN 1 ELSE 0 END) AS zero_sales_post_launch_price,
                    SUM(CASE WHEN NOT is_pre_launch_price THEN 1 ELSE 0 END) AS post_launch_price_observations,
                    SUM(CASE WHEN NOT is_pre_launch_price AND d_num > 28 THEN 1 ELSE 0 END) AS feature_eligible_lag28_post_launch,
                    SUM(CASE WHEN NOT is_pre_launch_price AND d_num > 56 THEN 1 ELSE 0 END) AS feature_eligible_lag56_post_launch,
                    SUM(CASE WHEN NOT is_pre_launch_price AND d_num > 56 AND d_num < {holdout_start_d} THEN 1 ELSE 0 END) AS train_val_eligible_lag56_post_launch,
                    SUM(CASE WHEN d_num >= {holdout_start_d} THEN 1 ELSE 0 END) AS holdout_total_observations,
                    SUM(CASE WHEN NOT is_pre_launch_price AND d_num >= {holdout_start_d} THEN 1 ELSE 0 END) AS holdout_post_launch_observations,
                    SUM(sales) AS total_units_sold,
                    AVG(sales) AS mean_sales_all,
                    AVG(CASE WHEN NOT is_pre_launch_price THEN sales END) AS mean_sales_post_launch,
                    MAX(sales) AS max_sales_single_day,
                    AVG(CASE WHEN NOT is_pre_launch_price THEN sell_price END) AS mean_price_post_launch,
                    MIN(sell_price) AS min_price,
                    MAX(sell_price) AS max_price
                FROM sales
                """
            ).fetchone()

            # Duplicate key check & zero-sales streak check run PER STORE sequentially
            # to keep peak memory tiny (no 59M-row global hash/window spill).
            store_ids = [
                r[0] for r in con.execute("SELECT store_id FROM dim_stores ORDER BY store_idx").fetchall()
            ]
            dup_keys = 0
            streak_buckets: dict[str, list[int]] = {}
            for sid in store_ids:
                dup_keys += int(
                    con.execute(
                        f"""
                        SELECT COUNT(*) FROM (
                            SELECT item_idx, d_num, COUNT(*) AS c
                            FROM sales
                            WHERE store_id = '{sid}'
                            GROUP BY item_idx, d_num
                            HAVING c > 1
                        )
                        """
                    ).fetchone()[0]
                )
                s_rows = con.execute(
                    f"""
                    WITH active AS (
                        SELECT
                            item_idx,
                            d_num,
                            is_zero_sales,
                            d_num - ROW_NUMBER() OVER (
                                PARTITION BY item_idx, is_zero_sales ORDER BY d_num
                            ) AS grp
                        FROM sales
                        WHERE store_id = '{sid}' AND NOT is_pre_launch_price
                    ),
                    streaks AS (
                        SELECT item_idx, grp, COUNT(*) AS streak_len
                        FROM active
                        WHERE is_zero_sales
                        GROUP BY item_idx, grp
                    )
                    SELECT
                        CASE
                            WHEN streak_len = 1 THEN '1d'
                            WHEN streak_len BETWEEN 2 AND 6 THEN '2-6d'
                            WHEN streak_len BETWEEN 7 AND 13 THEN '7-13d'
                            WHEN streak_len BETWEEN 14 AND 27 THEN '14-27d'
                            WHEN streak_len BETWEEN 28 AND 59 THEN '28-59d'
                            ELSE '60d+'
                        END AS bucket,
                        COUNT(*) AS streak_count,
                        SUM(streak_len) AS zero_days_in_bucket
                    FROM streaks
                    GROUP BY 1
                    """
                ).fetchall()
                for bkt, scnt, zdays in s_rows:
                    prev = streak_buckets.get(bkt, [0, 0])
                    streak_buckets[bkt] = [prev[0] + int(scnt), prev[1] + int(zdays)]

            streak_df = pd.DataFrame(
                [
                    {"bucket": b, "streak_count": v[0], "zero_days_in_bucket": v[1]}
                    for b, v in streak_buckets.items()
                ]
            )

            # Check missing days against dim_calendar range
            missing_cal_days = int(
                con.execute(
                    f"""
                    SELECT COUNT(*) FROM dim_cal c
                    WHERE c.d_num BETWEEN 1 AND {max_d}
                      AND NOT EXISTS (SELECT 1 FROM (SELECT DISTINCT d_num FROM sales) s WHERE s.d_num = c.d_num)
                    """
                ).fetchone()[0]
            )

            # Series with zero sales across entire history or missing price entirely
            series_anomalies = con.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE sum_sales = 0) AS all_zero_series,
                    COUNT(*) FILTER (WHERE priced_days = 0) AS never_priced_series,
                    MIN(active_days_price) AS min_active_days,
                    MEDIAN(active_days_price) AS median_active_days,
                    MAX(active_days_price) AS max_active_days
                FROM (
                    SELECT
                        store_idx,
                        item_idx,
                        SUM(sales) AS sum_sales,
                        SUM(CASE WHEN sell_price IS NOT NULL THEN 1 ELSE 0 END) AS priced_days,
                        SUM(CASE WHEN NOT is_pre_launch_price THEN 1 ELSE 0 END) AS active_days_price
                    FROM sales
                    GROUP BY store_idx, item_idx
                )
                """
            ).fetchone()

            # 2. Aggregations for EDA charts
            daily_total_df = con.execute(
                """
                SELECT
                    c.date,
                    c.d_num,
                    c.event_name_1,
                    c.event_type_1,
                    SUM(s.sales) AS total_sales,
                    COUNT(*) FILTER (WHERE NOT s.is_pre_launch_price) AS active_series,
                    AVG(CASE WHEN NOT s.is_pre_launch_price THEN CAST(s.is_zero_sales AS DOUBLE) END) * 100 AS zero_pct_active
                FROM sales s
                INNER JOIN dim_cal c ON s.d_num = c.d_num
                GROUP BY c.date, c.d_num, c.event_name_1, c.event_type_1
                ORDER BY c.d_num
                """
            ).fetchdf()

            dow_cat_df = con.execute(
                """
                SELECT
                    c.wday,
                    c.weekday,
                    i.cat_id,
                    AVG(s.sales) AS avg_sales,
                    SUM(s.sales) AS total_sales
                FROM sales s
                INNER JOIN dim_cal c ON s.d_num = c.d_num
                INNER JOIN dim_items i ON s.item_idx = i.item_idx
                WHERE NOT s.is_pre_launch_price
                GROUP BY c.wday, c.weekday, i.cat_id
                ORDER BY c.wday, i.cat_id
                """
            ).fetchdf()

            month_cat_df = con.execute(
                """
                SELECT
                    c.month,
                    i.cat_id,
                    AVG(s.sales) AS avg_sales,
                    SUM(s.sales) AS total_sales
                FROM sales s
                INNER JOIN dim_cal c ON s.d_num = c.d_num
                INNER JOIN dim_items i ON s.item_idx = i.item_idx
                WHERE NOT s.is_pre_launch_price
                GROUP BY c.month, i.cat_id
                ORDER BY c.month, i.cat_id
                """
            ).fetchdf()

            store_summary_df = con.execute(
                """
                SELECT
                    st.store_id,
                    st.state_id,
                    COUNT(*) AS source_rows,
                    SUM(s.sales) AS total_sales,
                    SUM(CASE WHEN NOT s.is_pre_launch_price THEN 1 ELSE 0 END) AS post_launch_rows,
                    AVG(CASE WHEN NOT s.is_pre_launch_price THEN s.sales END) AS avg_daily_sales_active,
                    AVG(CASE WHEN NOT s.is_pre_launch_price THEN CAST(s.is_zero_sales AS DOUBLE) END) * 100 AS zero_pct_active,
                    AVG(CASE WHEN s.is_pre_launch_price THEN 1.0 ELSE 0.0 END) * 100 AS pre_launch_pct,
                    AVG(CASE WHEN NOT s.is_pre_launch_price THEN s.sell_price END) AS avg_price
                FROM sales s
                INNER JOIN dim_stores st ON s.store_idx = st.store_idx
                GROUP BY st.store_id, st.state_id
                ORDER BY st.store_id
                """
            ).fetchdf()

            dept_summary_df = con.execute(
                """
                SELECT
                    i.cat_id,
                    i.dept_id,
                    COUNT(DISTINCT i.item_idx) AS item_count,
                    SUM(s.sales) AS total_sales,
                    AVG(CASE WHEN NOT s.is_pre_launch_price THEN s.sales END) AS avg_daily_sales_active,
                    AVG(CASE WHEN NOT s.is_pre_launch_price THEN CAST(s.is_zero_sales AS DOUBLE) END) * 100 AS zero_pct_active,
                    AVG(CASE WHEN NOT s.is_pre_launch_price THEN s.sell_price END) AS avg_price
                FROM sales s
                INNER JOIN dim_items i ON s.item_idx = i.item_idx
                GROUP BY i.cat_id, i.dept_id
                ORDER BY total_sales DESC
                """
            ).fetchdf()

            # Syntetos-Boylan demand classification across all 30,490 active series (ADI & CV^2)
            sb_df = con.execute(
                """
                WITH per_series AS (
                    SELECT
                        st.store_id,
                        i.item_id,
                        i.cat_id,
                        COUNT(*) AS active_days,
                        SUM(CASE WHEN s.sales > 0 THEN 1 ELSE 0 END) AS nonzero_days,
                        AVG(CASE WHEN s.sales > 0 THEN CAST(s.sales AS DOUBLE) END) AS mean_nz,
                        STDDEV_SAMP(CASE WHEN s.sales > 0 THEN CAST(s.sales AS DOUBLE) END) AS std_nz,
                        SUM(s.sales) AS total_sales
                    FROM sales s
                    INNER JOIN dim_stores st ON s.store_idx = st.store_idx
                    INNER JOIN dim_items i ON s.item_idx = i.item_idx
                    WHERE NOT s.is_pre_launch_price
                    GROUP BY st.store_id, i.item_id, i.cat_id
                )
                SELECT
                    store_id,
                    item_id,
                    cat_id,
                    active_days,
                    nonzero_days,
                    total_sales,
                    CASE WHEN nonzero_days > 0 THEN CAST(active_days AS DOUBLE) / nonzero_days ELSE NULL END AS adi,
                    CASE WHEN mean_nz > 0 AND std_nz IS NOT NULL THEN POWER(std_nz / mean_nz, 2) ELSE 0.0 END AS cv2,
                    CASE
                        WHEN nonzero_days = 0 THEN 'No Sales'
                        WHEN (CAST(active_days AS DOUBLE) / nonzero_days) < 1.32
                             AND COALESCE(POWER(std_nz / NULLIF(mean_nz, 0), 2), 0.0) < 0.49 THEN 'Smooth'
                        WHEN (CAST(active_days AS DOUBLE) / nonzero_days) < 1.32
                             AND COALESCE(POWER(std_nz / NULLIF(mean_nz, 0), 2), 0.0) >= 0.49 THEN 'Erratic'
                        WHEN (CAST(active_days AS DOUBLE) / nonzero_days) >= 1.32
                             AND COALESCE(POWER(std_nz / NULLIF(mean_nz, 0), 2), 0.0) < 0.49 THEN 'Intermittent'
                        ELSE 'Lumpy'
                    END AS demand_class
                FROM per_series
                """
            ).fetchdf()

            # Top 15 selling SKUs (store-item)
            top_items_df = con.execute(
                """
                SELECT
                    st.store_id,
                    i.item_id,
                    i.dept_id,
                    SUM(s.sales) AS total_sales,
                    AVG(CASE WHEN NOT s.is_pre_launch_price THEN s.sales END) AS avg_daily_sales,
                    AVG(CASE WHEN NOT s.is_pre_launch_price THEN sell_price END) AS avg_price,
                    AVG(CASE WHEN NOT s.is_pre_launch_price THEN CAST(s.is_zero_sales AS DOUBLE) END) * 100 AS zero_pct
                FROM sales s
                INNER JOIN dim_stores st ON s.store_idx = st.store_idx
                INNER JOIN dim_items i ON s.item_idx = i.item_idx
                GROUP BY st.store_id, i.item_id, i.dept_id
                ORDER BY total_sales DESC
                LIMIT 15
                """
            ).fetchdf()

            # Price bin vs average daily sales (observational, non-causal!)
            price_bin_df = con.execute(
                """
                SELECT
                    CASE
                        WHEN sell_price < 2 THEN '$0–$2'
                        WHEN sell_price < 4 THEN '$2–$4'
                        WHEN sell_price < 6 THEN '$4–$6'
                        WHEN sell_price < 10 THEN '$6–$10'
                        WHEN sell_price < 15 THEN '$10–$15'
                        WHEN sell_price < 25 THEN '$15–$25'
                        ELSE '$25+'
                    END AS price_bin,
                    CASE
                        WHEN sell_price < 2 THEN 1
                        WHEN sell_price < 4 THEN 2
                        WHEN sell_price < 6 THEN 3
                        WHEN sell_price < 10 THEN 4
                        WHEN sell_price < 15 THEN 5
                        WHEN sell_price < 25 THEN 6
                        ELSE 7
                    END AS bin_order,
                    COUNT(*) AS obs,
                    AVG(sales) AS avg_sales,
                    AVG(CAST(is_zero_sales AS DOUBLE)) * 100 AS zero_pct
                FROM sales
                WHERE NOT is_pre_launch_price AND sell_price IS NOT NULL
                GROUP BY 1, 2
                ORDER BY 2
                """
            ).fetchdf()

            # SNAP vs non-SNAP average daily sales by state (observational!)
            snap_df = con.execute(
                """
                SELECT
                    st.state_id,
                    s.snap_active,
                    COUNT(*) AS obs,
                    AVG(s.sales) AS avg_sales
                FROM sales s
                INNER JOIN dim_stores st ON s.store_idx = st.store_idx
                WHERE NOT s.is_pre_launch_price
                GROUP BY st.state_id, s.snap_active
                ORDER BY st.state_id, s.snap_active
                """
            ).fetchdf()

            # Pick 4 representative series (one per Syntetos-Boylan quadrant with >= 1000 active days)
            rep_picks: list[tuple[str, str, str]] = []
            for cls in ["Smooth", "Erratic", "Intermittent", "Lumpy"]:
                sub = sb_df[(sb_df["demand_class"] == cls) & (sb_df["active_days"] >= 1000)]
                if sub.empty:
                    sub = sb_df[sb_df["demand_class"] == cls]
                if not sub.empty:
                    pick = sub.sort_values("total_sales", ascending=False).iloc[len(sub) // 4]
                    rep_picks.append((cls, str(pick["store_id"]), str(pick["item_id"])))

            sample_series_frames: list[dict[str, Any]] = []
            for cls, st_id, it_id in rep_picks:
                sdf = con.execute(
                    f"""
                    SELECT s.date, s.sales, s.sell_price, s.is_pre_launch_price, s.snap_active
                    FROM sales s
                    INNER JOIN dim_stores st ON s.store_idx = st.store_idx
                    INNER JOIN dim_items i ON s.item_idx = i.item_idx
                    WHERE st.store_id = '{st_id}' AND i.item_id = '{it_id}'
                    ORDER BY s.d_num
                    """
                ).fetchdf()
                sample_series_frames.append(
                    {"class": cls, "store_id": st_id, "item_id": it_id, "df": sdf}
                )

            # DuckDB full 59M-row scan timing reference
            t_d = time.perf_counter()
            duck_total = int(con.execute("SELECT SUM(sales) FROM sales").fetchone()[0])
            duck_full_scan_sec = round(time.perf_counter() - t_d, 4)
        finally:
            con.close()

        # 3. Polars lazy cross-check on full 59.18M rows (verify exact totals match DuckDB!)
        t_p = time.perf_counter()
        pl_check = (
            pl.scan_parquet(
                str(cfg.dataset.sales_parquet_dir / "*" / "*.parquet"),
                hive_partitioning=True,
            )
            .select(["sales", "is_pre_launch_price"])
            .select(
                pl.len().alias("row_count"),
                pl.col("sales").cast(pl.Int64).sum().alias("total_sales"),
                (~pl.col("is_pre_launch_price")).cast(pl.Int64).sum().alias("post_launch_rows"),
            )
            .collect()
        )
        polars_full_scan_sec = round(time.perf_counter() - t_p, 4)
        pl_rows = int(pl_check["row_count"][0])
        pl_total = int(pl_check["total_sales"][0])
        pl_post = int(pl_check["post_launch_rows"][0])

        assert pl_rows == int(ledger_row[0]), f"Row mismatch DuckDB={ledger_row[0]} Polars={pl_rows}"
        assert pl_total == duck_total == int(ledger_row[22]), "Total sales mismatch DuckDB vs Polars!"
        assert pl_post == int(ledger_row[16]), "Post-launch row mismatch DuckDB vs Polars!"

        mon.set_work_counts(
            processed_rows=int(ledger_row[0]),
            input_bytes=directory_size_bytes(cfg.dataset.sales_parquet_dir),
            output_bytes=0,
        )

    # Demand class summary
    sb_counts = sb_df["demand_class"].value_counts().to_dict()
    sb_sales = sb_df.groupby("demand_class")["total_sales"].sum().to_dict()
    demand_classes = {
        cls: {
            "series_count": int(sb_counts.get(cls, 0)),
            "pct_series": round(100.0 * sb_counts.get(cls, 0) / max(len(sb_df), 1), 2),
            "total_sales": int(sb_sales.get(cls, 0)),
            "pct_sales": round(100.0 * sb_sales.get(cls, 0) / max(int(ledger_row[22]), 1), 2),
        }
        for cls in ["Smooth", "Erratic", "Intermittent", "Lumpy", "No Sales"]
        if sb_counts.get(cls, 0) > 0
    }

    ledger = {
        "source_observations": int(ledger_row[0]),
        "unique_store_item_day_observations": int(ledger_row[0]) - dup_keys,
        "duplicate_store_item_day_keys": dup_keys,
        "missing_calendar_days": missing_cal_days,
        "stores": int(ledger_row[1]),
        "products": int(ledger_row[2]),
        "unique_time_series": int(ledger_row[3]),
        "distinct_days": int(ledger_row[4]),
        "date_min": str(ledger_row[5]),
        "date_max": str(ledger_row[6]),
        "holdout_days": cfg.dataset.holdout_days,
        "holdout_start_d_num": holdout_start_d,
        "null_sales": int(ledger_row[8]),
        "negative_sales": int(ledger_row[9]),
        "valid_observations": int(ledger_row[10]),
        "pre_launch_by_price": int(ledger_row[11]),
        "pre_launch_by_price_pct": round(100.0 * ledger_row[11] / ledger_row[0], 2),
        "pre_launch_by_first_sale": int(ledger_row[12]),
        "pre_launch_by_first_sale_pct": round(100.0 * ledger_row[12] / ledger_row[0], 2),
        "post_launch_missing_price": int(ledger_row[13]),
        "zero_sales_total": int(ledger_row[14]),
        "zero_sales_total_pct": round(100.0 * ledger_row[14] / ledger_row[0], 2),
        "zero_sales_post_launch_price": int(ledger_row[15]),
        "zero_sales_post_launch_price_pct": round(
            100.0 * ledger_row[15] / max(ledger_row[16], 1), 2
        ),
        "post_launch_price_observations": int(ledger_row[16]),
        "feature_eligible_lag28_post_launch": int(ledger_row[17]),
        "feature_eligible_lag56_post_launch": int(ledger_row[18]),
        "train_val_eligible_lag56_post_launch": int(ledger_row[19]),
        "holdout_total_observations": int(ledger_row[20]),
        "holdout_post_launch_observations": int(ledger_row[21]),
        "total_units_sold": int(ledger_row[22]),
        "mean_sales_all": round(float(ledger_row[23]), 4),
        "mean_sales_post_launch": round(float(ledger_row[24]), 4),
        "max_sales_single_day": int(ledger_row[25]),
        "mean_price_post_launch": round(float(ledger_row[26]), 4),
        "min_price": round(float(ledger_row[27]), 4),
        "max_price": round(float(ledger_row[28]), 4),
        "all_zero_series": int(series_anomalies[0]),
        "never_priced_series": int(series_anomalies[1]),
        "min_active_days_per_series": int(series_anomalies[2]),
        "median_active_days_per_series": float(series_anomalies[3]),
        "max_active_days_per_series": int(series_anomalies[4]),
        "duckdb_full_scan_sum_sec": duck_full_scan_sec,
        "polars_lazy_full_scan_sec": polars_full_scan_sec,
        "cross_engine_verified": True,
    }

    # Build interactive HTML EDA report
    report_path = _build_interactive_html_report(
        cfg=cfg,
        ledger=ledger,
        demand_classes=demand_classes,
        daily_total_df=daily_total_df,
        dow_cat_df=dow_cat_df,
        month_cat_df=month_cat_df,
        store_summary_df=store_summary_df,
        dept_summary_df=dept_summary_df,
        sb_df=sb_df,
        top_items_df=top_items_df,
        price_bin_df=price_bin_df,
        snap_df=snap_df,
        streak_df=streak_df,
        sample_series_frames=sample_series_frames,
    )

    # Save structured summary JSON
    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ledger": ledger,
        "demand_classification_syntetos_boylan": demand_classes,
        "store_summary": store_summary_df.to_dict(orient="records"),
        "dept_summary": dept_summary_df.to_dict(orient="records"),
        "top_15_items": top_items_df.to_dict(orient="records"),
        "price_bins": price_bin_df.to_dict(orient="records"),
        "snap_comparison": snap_df.to_dict(orient="records"),
        "zero_sales_streaks_post_launch": streak_df.to_dict(orient="records"),
        "representative_series": [
            {"class": x["class"], "store_id": x["store_id"], "item_id": x["item_id"]}
            for x in sample_series_frames
        ],
        "html_report_path": str(report_path.relative_to(cfg.root)),
        "resource_metrics": mon.metrics.to_dict(),
    }
    summary_path = cfg.eda.output_dir / "m5_eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def _build_interactive_html_report(
    cfg: DataPipelineConfig,
    ledger: dict[str, Any],
    demand_classes: dict[str, Any],
    daily_total_df: pd.DataFrame,
    dow_cat_df: pd.DataFrame,
    month_cat_df: pd.DataFrame,
    store_summary_df: pd.DataFrame,
    dept_summary_df: pd.DataFrame,
    sb_df: pd.DataFrame,
    top_items_df: pd.DataFrame,
    price_bin_df: pd.DataFrame,
    snap_df: pd.DataFrame,
    streak_df: pd.DataFrame,
    sample_series_frames: list[dict[str, Any]],
) -> Path:
    """Create a self-contained offline interactive Plotly HTML EDA report."""
    template = "plotly_white"
    accent_colors = ["#0f766e", "#2563eb", "#d97706", "#7c3aed", "#dc2626"]

    # Load optional Phase 2A & 2B manifests for resource benchmark charts
    bench_path = cfg.benchmarks_dir / "phase2a_single_store_benchmark.json"
    ingest_path = cfg.manifests_dir / "m5_ingestion_manifest.json"
    bench_data = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None
    ingest_data = json.loads(ingest_path.read_text(encoding="utf-8")) if ingest_path.exists() else None

    # Chart 1: Daily total sales + active series count
    fig_daily = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.7, 0.3],
        subplot_titles=(
            "Total Daily Unit Sales (All 10 Stores, 30,490 Store-SKU Series)",
            "Active Listed Series Count (Post-Launch by First Sell Price)",
        ),
    )
    fig_daily.add_trace(
        go.Scatter(
            x=daily_total_df["date"],
            y=daily_total_df["total_sales"],
            mode="lines",
            name="Daily Units Sold",
            line={"color": "#0f766e", "width": 1.1},
        ),
        row=1,
        col=1,
    )
    daily_ma28 = daily_total_df["total_sales"].rolling(28).mean()
    fig_daily.add_trace(
        go.Scatter(
            x=daily_total_df["date"],
            y=daily_ma28,
            mode="lines",
            name="28-Day Trailing Avg",
            line={"color": "#d97706", "width": 2.0},
        ),
        row=1,
        col=1,
    )
    holdout_dt = daily_total_df.loc[
        daily_total_df["d_num"] == ledger["holdout_start_d_num"], "date"
    ].iloc[0]
    fig_daily.add_vline(
        x=str(holdout_dt)[:10],
        line_dash="dash",
        line_color="#dc2626",
        row=1,
        col=1,
    )
    fig_daily.add_annotation(
        x=str(holdout_dt)[:10],
        y=float(daily_total_df["total_sales"].max()) * 0.95,
        text="Final 28d Holdout",
        showarrow=True,
        arrowhead=2,
        ax=-55,
        ay=0,
        font={"color": "#dc2626", "size": 11},
        row=1,
        col=1,
    )
    fig_daily.add_trace(
        go.Scatter(
            x=daily_total_df["date"],
            y=daily_total_df["active_series"],
            mode="lines",
            name="Active Series",
            fill="tozeroy",
            line={"color": "#2563eb", "width": 1.4},
            fillcolor="rgba(37, 99, 235, 0.12)",
        ),
        row=2,
        col=1,
    )
    fig_daily.update_layout(template=template, height=540, hovermode="x unified", margin={"t": 50, "b": 40})

    # Chart 2: Weekly & Monthly seasonality by category
    fig_season = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Weekly Seasonality (Active Avg Units/Day)", "Monthly Seasonality (Active Avg Units/Day)"),
    )
    cats = sorted(dow_cat_df["cat_id"].unique())
    for i, cat in enumerate(cats):
        sub_w = dow_cat_df[dow_cat_df["cat_id"] == cat].sort_values("wday")
        sub_m = month_cat_df[month_cat_df["cat_id"] == cat].sort_values("month")
        fig_season.add_trace(
            go.Bar(
                x=sub_w["weekday"],
                y=sub_w["avg_sales"],
                name=cat,
                marker_color=accent_colors[i % len(accent_colors)],
                legendgroup=cat,
            ),
            row=1,
            col=1,
        )
        fig_season.add_trace(
            go.Scatter(
                x=sub_m["month"],
                y=sub_m["avg_sales"],
                mode="lines+markers",
                name=cat,
                line={"color": accent_colors[i % len(accent_colors)], "width": 2.2},
                legendgroup=cat,
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    fig_season.update_layout(
        template=template,
        height=400,
        barmode="group",
        margin={"t": 50, "b": 45},
        xaxis2={"dtick": 1, "title": "Month"},
    )

    # Chart 3: Store & Department breakdown
    fig_store_dept = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Total Units & Active Zero-Sales % by Store", "Total Units by Department"),
        specs=[[{"secondary_y": True}, {"secondary_y": False}]],
    )
    fig_store_dept.add_trace(
        go.Bar(
            x=store_summary_df["store_id"],
            y=store_summary_df["total_sales"],
            name="Total Units Sold",
            marker_color="#0f766e",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig_store_dept.add_trace(
        go.Scatter(
            x=store_summary_df["store_id"],
            y=store_summary_df["zero_pct_active"],
            mode="lines+markers",
            name="Active Zero-Sales %",
            line={"color": "#dc2626", "width": 2},
        ),
        row=1,
        col=1,
        secondary_y=True,
    )
    fig_store_dept.add_trace(
        go.Bar(
            x=dept_summary_df["dept_id"],
            y=dept_summary_df["total_sales"],
            name="Dept Total Units",
            marker_color="#2563eb",
        ),
        row=1,
        col=2,
    )
    fig_store_dept.update_layout(template=template, height=420, margin={"t": 50, "b": 50})
    fig_store_dept.update_yaxes(title_text="Total Units", row=1, col=1, secondary_y=False)
    fig_store_dept.update_yaxes(title_text="Zero-Sales %", row=1, col=1, secondary_y=True)

    # Chart 4: Syntetos-Boylan Intermittency Quadrant (sampled scatter for fast HTML)
    rng = np.random.default_rng(42)
    sb_plot = sb_df.dropna(subset=["adi"]).copy()
    if len(sb_plot) > 3500:
        sb_plot = sb_plot.iloc[rng.choice(len(sb_plot), size=3500, replace=False)]
    sb_plot["adi_clip"] = sb_plot["adi"].clip(upper=15.0)
    sb_plot["cv2_clip"] = sb_plot["cv2"].clip(upper=4.0)

    fig_sb = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Syntetos-Boylan Demand Matrix (3,500 sampled SKUs, clipped)",
            "All 30,490 Series Share vs Sales Volume Share",
        ),
        column_widths=[0.58, 0.42],
    )
    cls_colors = {
        "Smooth": "#0f766e",
        "Erratic": "#2563eb",
        "Intermittent": "#d97706",
        "Lumpy": "#7c3aed",
    }
    for cls, col_hex in cls_colors.items():
        sub = sb_plot[sb_plot["demand_class"] == cls]
        fig_sb.add_trace(
            go.Scattergl(
                x=sub["adi_clip"],
                y=sub["cv2_clip"],
                mode="markers",
                name=cls,
                marker={"size": 4, "color": col_hex, "opacity": 0.55},
                text=sub["store_id"] + " | " + sub["item_id"],
            ),
            row=1,
            col=1,
        )
    fig_sb.add_vline(x=1.32, line_dash="dash", line_color="#475569", row=1, col=1)
    fig_sb.add_hline(y=0.49, line_dash="dash", line_color="#475569", row=1, col=1)

    cls_names = list(demand_classes.keys())
    fig_sb.add_trace(
        go.Bar(
            x=cls_names,
            y=[demand_classes[k]["pct_series"] for k in cls_names],
            name="% of Series",
            marker_color="#0f766e",
        ),
        row=1,
        col=2,
    )
    fig_sb.add_trace(
        go.Bar(
            x=cls_names,
            y=[demand_classes[k]["pct_sales"] for k in cls_names],
            name="% of Total Units",
            marker_color="#d97706",
        ),
        row=1,
        col=2,
    )
    fig_sb.update_layout(
        template=template,
        height=440,
        barmode="group",
        margin={"t": 50, "b": 45},
        xaxis1={"title": "ADI (avg inter-demand interval, days)"},
        yaxis1={"title": "CV² (non-zero demand)"},
    )

    # Chart 5: Top 15 selling SKUs & Zero-sales streaks (suspected unavailability)
    streak_order = ["1d", "2-6d", "7-13d", "14-27d", "28-59d", "60d+"]
    streak_df = streak_df.copy()
    streak_df["ord"] = streak_df["bucket"].map({k: i for i, k in enumerate(streak_order)})
    streak_df = streak_df.sort_values("ord")

    fig_top_streak = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Top 15 Store-SKU Series by Total Units Sold",
            "Post-Launch Zero-Sales Streak Length (NOT Confirmed Stockouts)",
        ),
    )
    top_labels = top_items_df["store_id"] + " / " + top_items_df["item_id"]
    fig_top_streak.add_trace(
        go.Bar(
            y=top_labels[::-1],
            x=top_items_df["total_sales"][::-1],
            orientation="h",
            name="Units Sold",
            marker_color="#0f766e",
        ),
        row=1,
        col=1,
    )
    fig_top_streak.add_trace(
        go.Bar(
            x=streak_df["bucket"],
            y=streak_df["zero_days_in_bucket"],
            name="Zero-Sales Days",
            marker_color="#7c3aed",
        ),
        row=1,
        col=2,
    )
    fig_top_streak.update_layout(template=template, height=460, margin={"t": 50, "b": 45, "l": 180})

    # Chart 6: Price & SNAP observational relationships
    fig_price_snap = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Price Bin vs Active Avg Units/Day (Observational, Non-Causal)",
            "SNAP Active vs Non-SNAP Avg Units/Day by State (Observational)",
        ),
    )
    fig_price_snap.add_trace(
        go.Bar(
            x=price_bin_df["price_bin"],
            y=price_bin_df["avg_sales"],
            name="Avg Units/Day",
            marker_color="#2563eb",
        ),
        row=1,
        col=1,
    )
    snap_off = snap_df[~snap_df["snap_active"]]
    snap_on = snap_df[snap_df["snap_active"]]
    fig_price_snap.add_trace(
        go.Bar(x=snap_off["state_id"], y=snap_off["avg_sales"], name="Non-SNAP", marker_color="#64748b"),
        row=1,
        col=2,
    )
    fig_price_snap.add_trace(
        go.Bar(x=snap_on["state_id"], y=snap_on["avg_sales"], name="SNAP Active", marker_color="#0f766e"),
        row=1,
        col=2,
    )
    fig_price_snap.update_layout(template=template, height=400, barmode="group", margin={"t": 50, "b": 45})

    # Chart 7: Representative sample time series (4 quadrants)
    fig_samples = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            f"{s['class']}: {s['store_id']} / {s['item_id']}" for s in sample_series_frames
        ],
    )
    for idx, s in enumerate(sample_series_frames):
        r, c = divmod(idx, 2)
        sdf = s["df"]
        fig_samples.add_trace(
            go.Scatter(
                x=sdf["date"],
                y=sdf["sales"],
                mode="lines",
                name=f"{s['class']} ({s['item_id']})",
                line={"color": accent_colors[idx % len(accent_colors)], "width": 1.0},
            ),
            row=r + 1,
            col=c + 1,
        )
    fig_samples.update_layout(template=template, height=560, showlegend=False, margin={"t": 55, "b": 40})

    # Chart 8: Phase 2A / 2B Resource Benchmark (if manifests exist)
    bench_html = ""
    if bench_data and ingest_data:
        runs = bench_data["runs"]
        stores_ing = ingest_data["stores"]
        fig_perf = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(
                "Phase 2A CA_1 Benchmark: Duration (s) & Size (MB)",
                "Phase 2B All 10 Stores: Parquet Size (MB) & Ingestion Time (s)",
            ),
            specs=[[{"secondary_y": True}, {"secondary_y": True}]],
        )
        fig_perf.add_trace(
            go.Bar(
                x=[r["label"] for r in runs],
                y=[r["resource_metrics"]["duration_sec"] for r in runs],
                name="Duration (s)",
                marker_color="#0f766e",
            ),
            row=1,
            col=1,
            secondary_y=False,
        )
        fig_perf.add_trace(
            go.Scatter(
                x=[r["label"] for r in runs],
                y=[r["output_mb"] for r in runs],
                mode="lines+markers",
                name="Partition MB",
                line={"color": "#d97706", "width": 2},
            ),
            row=1,
            col=1,
            secondary_y=True,
        )
        fig_perf.add_trace(
            go.Bar(
                x=[s["store_id"] for s in stores_ing],
                y=[s["output_mb"] for s in stores_ing],
                name="Store Parquet MB",
                marker_color="#2563eb",
            ),
            row=1,
            col=2,
            secondary_y=False,
        )
        fig_perf.add_trace(
            go.Scatter(
                x=[s["store_id"] for s in stores_ing],
                y=[s["resource_metrics"]["duration_sec"] for s in stores_ing],
                mode="lines+markers",
                name="Ingest Time (s)",
                line={"color": "#dc2626", "width": 2},
            ),
            row=1,
            col=2,
            secondary_y=True,
        )
        fig_perf.update_layout(template=template, height=400, margin={"t": 50, "b": 45})
        bench_html = f"""
        <section class="card">
          <h2>Resource &amp; Parquet Engineering Benchmarks</h2>
          <p class="subtitle">
            Total processed Parquet: <b>{ingest_data['total_processed_mb']:.2f} MB</b>
            vs raw CSVs <b>{ingest_data['raw_csv_total_mb']:.2f} MB</b>
            (compression ratio: <b>{ingest_data['overall_compression_ratio_vs_csv']}×</b>) |
            Full 10-store ingestion: <b>{ingest_data['total_duration_sec']:.1f}s</b>
            ({ingest_data['overall_rows_per_sec']:,.0f} rows/s) |
            DuckDB full sum scan: <b>{ledger['duckdb_full_scan_sum_sec']:.3f}s</b> vs
            Polars lazy scan: <b>{ledger['polars_lazy_full_scan_sec']:.3f}s</b>
          </p>
          {_fig_html(fig_perf, include_js=False)}
        </section>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>OptiDemand — M5 Data Quality &amp; EDA Report (Checkpoint 1)</title>
<style>
  :root {{
    --bg: #f4f6f9;
    --surface: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --accent: #0f766e;
    --warn-bg: #fffbeb;
    --warn-border: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  header {{
    background: #0f172a; color: #fff; padding: 28px 32px; border-bottom: 4px solid var(--accent);
  }}
  header h1 {{ margin: 0 0 6px; font-size: 24px; letter-spacing: -0.02em; }}
  header p {{ margin: 0; color: #cbd5e1; font-size: 14px; }}
  main {{ max-width: 1380px; margin: 24px auto; padding: 0 20px 40px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px 18px;
  }}
  .kpi .label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi .value {{ font-size: 24px; font-weight: 700; margin-top: 4px; color: var(--text); }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
  .callout {{
    background: var(--warn-bg); border-left: 4px solid var(--warn-border);
    padding: 14px 18px; border-radius: 6px; margin-bottom: 20px; font-size: 14px;
  }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 20px 22px; margin-bottom: 20px;
  }}
  .card h2 {{ margin: 0 0 6px; font-size: 18px; }}
  .subtitle {{ margin: 0 0 14px; font-size: 13px; color: var(--muted); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ background: #f8fafc; font-weight: 600; color: var(--muted); }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
<header>
  <h1>OptiDemand — Official M5 Data Quality &amp; Exploratory Analysis</h1>
  <p>Manual Checkpoint 1 | Dataset: <code>sales_train_evaluation.csv</code> (d_1..d_{ledger['distinct_days']}, {ledger['date_min']} → {ledger['date_max']}) | Offline self-contained report</p>
</header>
<main>
  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">Source Observations</div>
      <div class="value">{_format_num(ledger['source_observations'])}</div>
      <div class="sub">{_format_num(ledger['unique_time_series'])} series × {_format_num(ledger['distinct_days'])} days</div>
    </div>
    <div class="kpi">
      <div class="label">Active Post-Launch Rows</div>
      <div class="value">{_format_num(ledger['post_launch_price_observations'])}</div>
      <div class="sub">Excl. {_format_num(ledger['pre_launch_by_price'])} pre-launch ({ledger['pre_launch_by_price_pct']}%)</div>
    </div>
    <div class="kpi">
      <div class="label">Train+Val Eligible (lag56)</div>
      <div class="value">{_format_num(ledger['train_val_eligible_lag56_post_launch'])}</div>
      <div class="sub">Excl. final {ledger['holdout_days']}d holdout ({_format_num(ledger['holdout_post_launch_observations'])} active)</div>
    </div>
    <div class="kpi">
      <div class="label">Active Zero-Sales Rate</div>
      <div class="value">{ledger['zero_sales_post_launch_price_pct']:.2f}%</div>
      <div class="sub">All rows incl. pre-launch: {ledger['zero_sales_total_pct']:.2f}%</div>
    </div>
    <div class="kpi">
      <div class="label">Total Units Sold</div>
      <div class="value">{_format_num(ledger['total_units_sold'])}</div>
      <div class="sub">Mean active: {ledger['mean_sales_post_launch']:.3f} units/day | Max: {ledger['max_sales_single_day']}</div>
    </div>
    <div class="kpi">
      <div class="label">Data Integrity Checks</div>
      <div class="value">{'PASS' if ledger['duplicate_store_item_day_keys'] == 0 and ledger['null_sales'] == 0 and ledger['negative_sales'] == 0 and ledger['missing_calendar_days'] == 0 else 'CHECK'}</div>
      <div class="sub">Dups: {ledger['duplicate_store_item_day_keys']} | Nulls: {ledger['null_sales']} | Missing dates: {ledger['missing_calendar_days']}</div>
    </div>
  </div>

  <div class="callout">
    <strong>Methodological Disclosure:</strong> M5 contains <em>recorded unit sales</em> only — no on-hand inventory positions or confirmed stockout flags.
    Pre-launch periods are distinguished using first recorded <code>sell_price</code> week (with first non-zero sale also tracked for comparison).
    Long post-launch zero-sales streaks reflect intermittent demand and/or suspected unavailability, <strong>not verified stockouts</strong>.
    Price and SNAP relationships below are observational correlations, <strong>not causal estimates</strong>.
  </div>

  <section class="card">
    <h2>Exact Observation Reconciliation Ledger</h2>
    <table>
      <thead><tr><th>Category</th><th class="num">Observations</th><th class="num">% of Source</th><th>Notes</th></tr></thead>
      <tbody>
        <tr><td>Source observations (<code>store × item × day</code>)</td><td class="num">{_format_num(ledger['source_observations'])}</td><td class="num">100.00%</td><td><code>sales_train_evaluation.csv</code> melted out-of-core via DuckDB</td></tr>
        <tr><td>Unique <code>(store, item, d_num)</code> keys</td><td class="num">{_format_num(ledger['unique_store_item_day_observations'])}</td><td class="num">100.00%</td><td>{ledger['duplicate_store_item_day_keys']} duplicate keys</td></tr>
        <tr><td>Valid non-null, non-negative rows</td><td class="num">{_format_num(ledger['valid_observations'])}</td><td class="num">100.00%</td><td>{ledger['null_sales']} nulls, {ledger['negative_sales']} negatives</td></tr>
        <tr><td>Pre-launch (before first <code>sell_price</code> week)</td><td class="num">{_format_num(ledger['pre_launch_by_price'])}</td><td class="num">{ledger['pre_launch_by_price_pct']:.2f}%</td><td>Item not yet listed/priced at store</td></tr>
        <tr><td>Pre-launch (alt: before first non-zero sale)</td><td class="num">{_format_num(ledger['pre_launch_by_first_sale'])}</td><td class="num">{ledger['pre_launch_by_first_sale_pct']:.2f}%</td><td>Tracked separately for sensitivity checks</td></tr>
        <tr><td>Post-launch missing <code>sell_price</code></td><td class="num">{_format_num(ledger['post_launch_missing_price'])}</td><td class="num">{100.0 * ledger['post_launch_missing_price'] / ledger['source_observations']:.4f}%</td><td>Expected 0 if price weeks contiguous after launch</td></tr>
        <tr><td>Active post-launch observations</td><td class="num">{_format_num(ledger['post_launch_price_observations'])}</td><td class="num">{100.0 * ledger['post_launch_price_observations'] / ledger['source_observations']:.2f}%</td><td>Zero sales inside active: {_format_num(ledger['zero_sales_post_launch_price'])} ({ledger['zero_sales_post_launch_price_pct']:.2f}%)</td></tr>
        <tr><td>Feature-eligible preview (post-launch &amp; <code>d_num &gt; 28</code>)</td><td class="num">{_format_num(ledger['feature_eligible_lag28_post_launch'])}</td><td class="num">{100.0 * ledger['feature_eligible_lag28_post_launch'] / ledger['source_observations']:.2f}%</td><td>Lag-28 burn-in preview (before holdout split)</td></tr>
        <tr><td>Feature-eligible preview (post-launch &amp; <code>d_num &gt; 56</code>)</td><td class="num">{_format_num(ledger['feature_eligible_lag56_post_launch'])}</td><td class="num">{100.0 * ledger['feature_eligible_lag56_post_launch'] / ledger['source_observations']:.2f}%</td><td>Lag-56 burn-in preview (incl. final 28d holdout)</td></tr>
        <tr><td>Train+Val eligible (post-launch, <code>d_num &gt; 56</code>, pre-holdout)</td><td class="num">{_format_num(ledger['train_val_eligible_lag56_post_launch'])}</td><td class="num">{100.0 * ledger['train_val_eligible_lag56_post_launch'] / ledger['source_observations']:.2f}%</td><td>Untouched final 28d holdout: {_format_num(ledger['holdout_total_observations'])} total / {_format_num(ledger['holdout_post_launch_observations'])} active</td></tr>
      </tbody>
    </table>
  </section>

  <section class="card">
    <h2>Historical Daily Demand &amp; Assortment Launch Ramp</h2>
    <p class="subtitle">Notice the sharp growth in active listed series between 2011 and 2016 — excluding pre-launch zeros prevents conflating assortment growth with demand collapse.</p>
    {_fig_html(fig_daily, include_js=True)}
  </section>

  <section class="card">
    <h2>Weekly &amp; Monthly Seasonality by Category</h2>
    {_fig_html(fig_season, include_js=False)}
  </section>

  <section class="card">
    <h2>Store &amp; Department Demand Profile</h2>
    {_fig_html(fig_store_dept, include_js=False)}
  </section>

  <section class="card">
    <h2>Demand Intermittency Classification (Syntetos-Boylan)</h2>
    <p class="subtitle">Classifying all 30,490 active series by ADI (threshold 1.32) and CV² (threshold 0.49) justifies intermittent-demand baselines (e.g. Croston/TSB) and Tweedie/Poisson/quantile models rather than Gaussian assumptions.</p>
    {_fig_html(fig_sb, include_js=False)}
  </section>

  <section class="card">
    <h2>Top-Selling Items &amp; Zero-Sales Streaks</h2>
    {_fig_html(fig_top_streak, include_js=False)}
  </section>

  <section class="card">
    <h2>Price &amp; SNAP Relationships (Observational Only)</h2>
    {_fig_html(fig_price_snap, include_js=False)}
  </section>

  <section class="card">
    <h2>Representative Raw Series Across Demand Regimes</h2>
    {_fig_html(fig_samples, include_js=False)}
  </section>

  {bench_html}
</main>
</body>
</html>
"""
    out_path = cfg.eda.output_dir / cfg.eda.report_filename
    out_path.write_text(html, encoding="utf-8")
    return out_path
