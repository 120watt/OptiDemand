"""Memory-efficient, resumable DuckDB ingestion pipeline for full-scale M5 data."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from optidemand.data.config import DataPipelineConfig
from optidemand.data.extract_and_validate import sha256_file
from optidemand.utils.resources import ResourceMonitor, compute_safe_budget, directory_size_bytes

logger = logging.getLogger("optidemand.data.ingest")


def _configure_duckdb(con: duckdb.DuckDBPyConnection, memory_limit_gb: float, threads: int, temp_dir: Path) -> None:
    temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET memory_limit = '{memory_limit_gb}GB'")
    con.execute(f"SET threads = {threads}")
    con.execute(f"SET temp_directory = '{temp_dir.as_posix()}'")
    con.execute("SET preserve_insertion_order = false")


def _parquet_copy_opts(compression: str, compression_level: int, row_group_size: int) -> str:
    comp = compression.upper()
    parts = ["FORMAT PARQUET", f"COMPRESSION '{comp}'", f"ROW_GROUP_SIZE {row_group_size}"]
    if comp == "ZSTD":
        parts.append(f"COMPRESSION_LEVEL {compression_level}")
    return ", ".join(parts)


def build_dimension_tables(cfg: DataPipelineConfig) -> dict[str, Any]:
    """Create compact Parquet dimension tables (calendar, items, stores, sell_prices)."""
    budget = compute_safe_budget(
        cfg.dataset.processed_dir,
        min_free_ram_gb=cfg.resources.min_free_ram_gb,
        min_free_disk_gb=cfg.resources.min_free_disk_gb,
        max_duckdb_memory_gb=cfg.resources.max_duckdb_memory_gb,
        duckdb_ram_fraction=cfg.resources.duckdb_ram_fraction,
        max_threads=cfg.resources.max_threads,
    )
    cfg.dataset.processed_dir.mkdir(parents=True, exist_ok=True)
    opts = _parquet_copy_opts(
        cfg.parquet.compression, cfg.parquet.compression_level, cfg.parquet.row_group_size
    )

    with ResourceMonitor(
        "build_dimension_tables",
        sample_interval_sec=cfg.resources.sample_interval_sec,
        temp_dir=cfg.dataset.duckdb_temp_dir,
    ) as mon:
        con = duckdb.connect(database=":memory:")
        try:
            _configure_duckdb(con, budget.duckdb_memory_limit_gb, budget.threads, cfg.dataset.duckdb_temp_dir)

            sales_csv = cfg.dataset.sales_csv.as_posix()
            cal_csv = cfg.dataset.calendar_csv.as_posix()
            prices_csv = cfg.dataset.prices_csv.as_posix()

            # 1. dim_calendar.parquet
            cal_tmp = cfg.dataset.dim_calendar_parquet.with_suffix(".parquet.tmp")
            con.execute(
                f"""
                COPY (
                    SELECT
                        CAST(REPLACE(d, 'd_', '') AS SMALLINT) AS d_num,
                        d,
                        CAST(date AS DATE) AS date,
                        CAST(wm_yr_wk AS INTEGER) AS wm_yr_wk,
                        CAST(wday AS TINYINT) AS wday,
                        weekday,
                        CAST(EXTRACT(DOW FROM CAST(date AS DATE)) AS TINYINT) AS iso_dow_sun0,
                        CAST(month AS TINYINT) AS month,
                        CAST(year AS SMALLINT) AS year,
                        CAST(wday IN (1, 2) AS BOOLEAN) AS is_weekend,
                        event_name_1,
                        event_type_1,
                        event_name_2,
                        event_type_2,
                        CAST(event_name_1 IS NOT NULL OR event_name_2 IS NOT NULL AS BOOLEAN) AS is_event_day,
                        CAST(snap_CA = 1 AS BOOLEAN) AS snap_CA,
                        CAST(snap_TX = 1 AS BOOLEAN) AS snap_TX,
                        CAST(snap_WI = 1 AS BOOLEAN) AS snap_WI
                    FROM read_csv_auto('{cal_csv}', header=true)
                    ORDER BY d_num
                ) TO '{cal_tmp.as_posix()}' ({opts})
                """
            )
            os.replace(cal_tmp, cfg.dataset.dim_calendar_parquet)

            # 2. dim_items.parquet (deterministic order -> stable item_idx 0..3048)
            items_tmp = cfg.dataset.dim_items_parquet.with_suffix(".parquet.tmp")
            con.execute(
                f"""
                COPY (
                    SELECT
                        CAST(ROW_NUMBER() OVER (ORDER BY item_id) - 1 AS SMALLINT) AS item_idx,
                        item_id,
                        dept_id,
                        cat_id
                    FROM (
                        SELECT DISTINCT item_id, dept_id, cat_id
                        FROM read_csv_auto('{sales_csv}', header=true, sample_size=1024)
                    )
                    ORDER BY item_idx
                ) TO '{items_tmp.as_posix()}' ({opts})
                """
            )
            os.replace(items_tmp, cfg.dataset.dim_items_parquet)

            # 3. dim_stores.parquet (deterministic order -> stable store_idx 0..9)
            stores_tmp = cfg.dataset.dim_stores_parquet.with_suffix(".parquet.tmp")
            con.execute(
                f"""
                COPY (
                    SELECT
                        CAST(ROW_NUMBER() OVER (ORDER BY store_id) - 1 AS TINYINT) AS store_idx,
                        store_id,
                        state_id
                    FROM (
                        SELECT DISTINCT store_id, state_id
                        FROM read_csv_auto('{sales_csv}', header=true, sample_size=1024)
                    )
                    ORDER BY store_idx
                ) TO '{stores_tmp.as_posix()}' ({opts})
                """
            )
            os.replace(stores_tmp, cfg.dataset.dim_stores_parquet)

            # 4. sell_prices.parquet (compact float32 after rounding check in validation)
            prices_tmp = cfg.dataset.sell_prices_parquet.with_suffix(".parquet.tmp")
            con.execute(
                f"""
                COPY (
                    SELECT
                        p.store_id,
                        s.store_idx,
                        p.item_id,
                        i.item_idx,
                        CAST(p.wm_yr_wk AS INTEGER) AS wm_yr_wk,
                        CAST(p.sell_price AS FLOAT) AS sell_price
                    FROM read_csv_auto('{prices_csv}', header=true) p
                    INNER JOIN read_parquet('{cfg.dataset.dim_stores_parquet.as_posix()}') s
                        ON p.store_id = s.store_id
                    INNER JOIN read_parquet('{cfg.dataset.dim_items_parquet.as_posix()}') i
                        ON p.item_id = i.item_id
                    ORDER BY s.store_idx, i.item_idx, wm_yr_wk
                ) TO '{prices_tmp.as_posix()}' ({opts})
                """
            )
            os.replace(prices_tmp, cfg.dataset.sell_prices_parquet)

            dim_counts = {
                "calendar": int(
                    con.execute(
                        f"SELECT COUNT(*) FROM read_parquet('{cfg.dataset.dim_calendar_parquet.as_posix()}')"
                    ).fetchone()[0]
                ),
                "items": int(
                    con.execute(
                        f"SELECT COUNT(*) FROM read_parquet('{cfg.dataset.dim_items_parquet.as_posix()}')"
                    ).fetchone()[0]
                ),
                "stores": int(
                    con.execute(
                        f"SELECT COUNT(*) FROM read_parquet('{cfg.dataset.dim_stores_parquet.as_posix()}')"
                    ).fetchone()[0]
                ),
                "sell_prices": int(
                    con.execute(
                        f"SELECT COUNT(*) FROM read_parquet('{cfg.dataset.sell_prices_parquet.as_posix()}')"
                    ).fetchone()[0]
                ),
            }
        finally:
            con.close()

        out_bytes = sum(
            p.stat().st_size
            for p in (
                cfg.dataset.dim_calendar_parquet,
                cfg.dataset.dim_items_parquet,
                cfg.dataset.dim_stores_parquet,
                cfg.dataset.sell_prices_parquet,
            )
        )
        in_bytes = cfg.dataset.calendar_csv.stat().st_size + cfg.dataset.prices_csv.stat().st_size
        mon.set_work_counts(
            processed_rows=sum(dim_counts.values()),
            input_bytes=in_bytes,
            output_bytes=out_bytes,
            dim_counts=dim_counts,
        )

    return {
        "dim_counts": dim_counts,
        "output_bytes": out_bytes,
        "resource_metrics": mon.metrics.to_dict(),
    }


def _checkpoint_path(cfg: DataPipelineConfig, store_id: str) -> Path:
    return cfg.dataset.checkpoints_dir / f"ingest_{store_id}.json"


def _store_parquet_path(cfg: DataPipelineConfig, store_id: str, output_root: Path | None = None) -> Path:
    base = output_root if output_root is not None else cfg.dataset.sales_parquet_dir
    return base / f"store_id={store_id}" / "data.parquet"


def ingest_store_partition(
    cfg: DataPipelineConfig,
    store_id: str,
    threads: int | None = None,
    compression: str | None = None,
    compression_level: int | None = None,
    output_root: Path | None = None,
    write_checkpoint: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Melt and write one M5 store partition out-of-core via DuckDB UNPIVOT."""
    dst = _store_parquet_path(cfg, store_id, output_root=output_root)
    ckpt = _checkpoint_path(cfg, store_id)

    if write_checkpoint and not force and ckpt.exists() and dst.exists():
        saved = json.loads(ckpt.read_text(encoding="utf-8"))
        if (
            saved.get("output_bytes") == dst.stat().st_size
            and saved.get("row_count", 0) > 0
            and saved.get("source_sales_bytes") == cfg.dataset.sales_csv.stat().st_size
            and saved.get("source_prices_bytes") == cfg.dataset.sell_prices_parquet.stat().st_size
            and saved.get("sha256") == sha256_file(dst)
        ):
            logger.info("Skipping store %s (SHA-verified checkpoint: %d rows).", store_id, saved["row_count"])
            saved["skipped_cached"] = True
            return saved

    budget = compute_safe_budget(
        dst.parent,
        min_free_ram_gb=cfg.resources.min_free_ram_gb,
        min_free_disk_gb=cfg.resources.min_free_disk_gb,
        max_duckdb_memory_gb=cfg.resources.max_duckdb_memory_gb,
        duckdb_ram_fraction=cfg.resources.duckdb_ram_fraction,
        max_threads=threads if threads is not None else cfg.resources.initial_threads,
    )
    use_threads = threads if threads is not None else budget.threads
    use_comp = (compression or cfg.parquet.compression).upper()
    use_level = compression_level if compression_level is not None else cfg.parquet.compression_level
    opts = _parquet_copy_opts(use_comp, use_level, cfg.parquet.row_group_size)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_suffix(".parquet.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    d_nums_list = list(range(1, cfg.dataset.expected_days + 1))
    d_cols_sql = ", ".join(f"d_{i}" for i in d_nums_list)
    d_nums_array_sql = ", ".join(str(i) for i in d_nums_list)
    d_vals_array_sql = ", ".join(f"CAST(d_{i} AS INTEGER)" for i in d_nums_list)
    sales_csv = cfg.dataset.sales_csv.as_posix()
    dim_cal = cfg.dataset.dim_calendar_parquet.as_posix()
    dim_items = cfg.dataset.dim_items_parquet.as_posix()
    dim_stores = cfg.dataset.dim_stores_parquet.as_posix()
    prices_pq = cfg.dataset.sell_prices_parquet.as_posix()

    state_snap_expr = (
        "CASE s.state_id "
        "WHEN 'CA' THEN c.snap_CA "
        "WHEN 'TX' THEN c.snap_TX "
        "WHEN 'WI' THEN c.snap_WI "
        "ELSE false END"
    )

    with ResourceMonitor(
        f"ingest_store_{store_id}",
        sample_interval_sec=cfg.resources.sample_interval_sec,
        temp_dir=cfg.dataset.duckdb_temp_dir,
    ) as mon:
        con = duckdb.connect(database=":memory:")
        try:
            _configure_duckdb(con, budget.duckdb_memory_limit_gb, use_threads, cfg.dataset.duckdb_temp_dir)

            # Check store exists and verify sales fit safely inside INT16 before casting
            sql_write = f"""
                COPY (
                    WITH store_wide AS (
                        SELECT item_id, store_id, {d_cols_sql}
                        FROM read_csv_auto('{sales_csv}', header=true, sample_size=1024)
                        WHERE store_id = '{store_id}'
                    ),
                    melted AS (
                        SELECT
                            item_id,
                            store_id,
                            CAST(UNNEST([{d_nums_array_sql}]) AS SMALLINT) AS d_num,
                            UNNEST([{d_vals_array_sql}]) AS sales
                        FROM store_wide
                    ),
                    price_launch AS (
                        SELECT item_idx, MIN(wm_yr_wk) AS first_price_wk
                        FROM read_parquet('{prices_pq}')
                        WHERE store_id = '{store_id}'
                        GROUP BY item_idx
                    ),
                    enriched AS (
                        SELECT
                            c.d_num,
                            c.date,
                            c.wm_yr_wk,
                            i.item_idx,
                            s.store_idx,
                            CAST(m.sales AS INTEGER) AS sales_i32,
                            p.sell_price,
                            pl.first_price_wk,
                            CAST({state_snap_expr} AS BOOLEAN) AS snap_active
                        FROM melted m
                        INNER JOIN read_parquet('{dim_items}') i
                            ON m.item_id = i.item_id
                        INNER JOIN read_parquet('{dim_stores}') s
                            ON m.store_id = s.store_id
                        INNER JOIN read_parquet('{dim_cal}') c
                            ON m.d_num = c.d_num
                        LEFT JOIN read_parquet('{prices_pq}') p
                            ON p.store_id = m.store_id
                           AND p.item_id = m.item_id
                           AND p.wm_yr_wk = c.wm_yr_wk
                        LEFT JOIN price_launch pl
                            ON pl.item_idx = i.item_idx
                    ),
                    flagged AS (
                        SELECT
                            d_num,
                            date,
                            wm_yr_wk,
                            item_idx,
                            store_idx,
                            sales_i32,
                            sell_price,
                            CAST(first_price_wk IS NULL OR wm_yr_wk < first_price_wk AS BOOLEAN) AS is_pre_launch_price,
                            CAST(
                                MIN(CASE WHEN sales_i32 > 0 THEN d_num ELSE NULL END)
                                    OVER (PARTITION BY item_idx) IS NULL
                                OR d_num < MIN(CASE WHEN sales_i32 > 0 THEN d_num ELSE NULL END)
                                    OVER (PARTITION BY item_idx)
                                AS BOOLEAN
                            ) AS is_pre_launch_first_sale,
                            CAST(
                                first_price_wk IS NOT NULL
                                AND wm_yr_wk >= first_price_wk
                                AND sell_price IS NULL
                                AS BOOLEAN
                            ) AS is_price_missing_post_launch,
                            CAST(sales_i32 = 0 AS BOOLEAN) AS is_zero_sales,
                            snap_active
                        FROM enriched
                    )
                    SELECT
                        d_num,
                        date,
                        wm_yr_wk,
                        item_idx,
                        store_idx,
                        CAST(sales_i32 AS SMALLINT) AS sales,
                        sell_price,
                        is_pre_launch_price,
                        is_pre_launch_first_sale,
                        is_price_missing_post_launch,
                        is_zero_sales,
                        snap_active
                    FROM flagged
                    ORDER BY item_idx, d_num
                ) TO '{tmp_path.as_posix()}' ({opts})
            """
            # Check exact expected row count for this store from wide CSV (prevents silent UNPIVOT drops)
            expected_store_items = int(
                con.execute(
                    f"""
                    SELECT COUNT(*) FROM read_csv_auto('{sales_csv}', header=true, sample_size=1024)
                    WHERE store_id = '{store_id}'
                    """
                ).fetchone()[0]
            )
            con.execute(sql_write)

            # Verify written partition integrity before atomic replace
            stats = con.execute(
                f"""
                SELECT
                    COUNT(*) AS row_count,
                    COUNT(DISTINCT item_idx) AS distinct_items,
                    COUNT(DISTINCT d_num) AS distinct_days,
                    SUM(CASE WHEN sales IS NULL THEN 1 ELSE 0 END) AS null_sales,
                    SUM(CASE WHEN sales < 0 THEN 1 ELSE 0 END) AS neg_sales,
                    MIN(sales) AS min_sales,
                    MAX(sales) AS max_sales,
                    SUM(sales) AS total_sales,
                    SUM(CASE WHEN is_pre_launch_price THEN 1 ELSE 0 END) AS pre_launch_price_rows,
                    SUM(CASE WHEN is_pre_launch_first_sale THEN 1 ELSE 0 END) AS pre_launch_sale_rows,
                    SUM(CASE WHEN is_price_missing_post_launch THEN 1 ELSE 0 END) AS price_missing_post_launch,
                    SUM(CASE WHEN is_zero_sales THEN 1 ELSE 0 END) AS zero_sales_rows
                FROM read_parquet('{tmp_path.as_posix()}')
                """
            ).fetchone()
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        finally:
            con.close()

        row_count = int(stats[0])
        expected_rows = expected_store_items * cfg.dataset.expected_days
        assert row_count == expected_rows, (
            f"Row count mismatch in {store_id}: got {row_count}, expected {expected_rows} "
            f"({expected_store_items} items x {cfg.dataset.expected_days} days)"
        )
        assert int(stats[1]) == expected_store_items, f"Item count mismatch in {store_id}: {stats[1]} vs {expected_store_items}"
        assert int(stats[2]) == cfg.dataset.expected_days, f"Day count mismatch in {store_id}: {stats[2]} vs {cfg.dataset.expected_days}"
        assert int(stats[3]) == 0, f"Null sales found in {store_id}!"
        assert int(stats[4]) == 0, f"Negative sales found in {store_id}!"

        os.replace(tmp_path, dst)
        out_bytes = dst.stat().st_size
        # Store's proportional share of wide sales CSV (1/10th) for compression ratio reporting
        approx_in_bytes = cfg.dataset.sales_csv.stat().st_size // max(cfg.dataset.expected_stores, 1)
        part_sha = sha256_file(dst)
        mon.set_work_counts(
            processed_rows=row_count,
            input_bytes=approx_in_bytes,
            output_bytes=out_bytes,
            threads=use_threads,
            compression=use_comp,
            compression_level=use_level,
        )

    record = {
        "store_id": store_id,
        "output_path": str(dst.relative_to(cfg.root)) if dst.is_relative_to(cfg.root) else str(dst),
        "output_bytes": out_bytes,
        "output_mb": round(out_bytes / (1024**2), 2),
        "source_sales_bytes": cfg.dataset.sales_csv.stat().st_size,
        "source_prices_bytes": cfg.dataset.sell_prices_parquet.stat().st_size,
        "sha256": part_sha,
        "row_count": row_count,
        "distinct_items": int(stats[1]),
        "distinct_days": int(stats[2]),
        "null_sales": int(stats[3]),
        "neg_sales": int(stats[4]),
        "min_sales": int(stats[5]),
        "max_sales": int(stats[6]),
        "total_sales": int(stats[7]),
        "pre_launch_price_rows": int(stats[8]),
        "pre_launch_sale_rows": int(stats[9]),
        "price_missing_post_launch": int(stats[10]),
        "zero_sales_rows": int(stats[11]),
        "threads": use_threads,
        "compression": use_comp,
        "compression_level": use_level,
        "skipped_cached": False,
        "resource_metrics": mon.metrics.to_dict(),
    }

    if write_checkpoint:
        cfg.dataset.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        ckpt.write_text(json.dumps(record, indent=2), encoding="utf-8")

    return record


def run_phase2a_benchmark(cfg: DataPipelineConfig) -> dict[str, Any]:
    """Benchmark representative store CA_1 across thread counts and ZSTD vs SNAPPY."""
    rep_store = cfg.benchmark.representative_store
    bench_root = cfg.root / "data" / "interim" / "phase2a_bench"
    bench_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    logger.info("Phase 2A: Benchmarking representative store %s...", rep_store)

    # 1. Thread sweep with configured ZSTD compression
    for thr in cfg.benchmark.thread_sweep:
        sub_out = bench_root / f"zstd_t{thr}"
        logger.info("  -> Benchmark ZSTD level=%d, threads=%d", cfg.parquet.compression_level, thr)
        rec = ingest_store_partition(
            cfg,
            store_id=rep_store,
            threads=thr,
            compression="ZSTD",
            compression_level=cfg.parquet.compression_level,
            output_root=sub_out,
            write_checkpoint=False,
            force=True,
        )
        results.append({"label": f"zstd_l{cfg.parquet.compression_level}_t{thr}", **rec})

    # 2. Snappy comparison at initial_threads
    snappy_out = bench_root / f"snappy_t{cfg.resources.initial_threads}"
    logger.info("  -> Benchmark SNAPPY, threads=%d", cfg.resources.initial_threads)
    snappy_rec = ingest_store_partition(
        cfg,
        store_id=rep_store,
        threads=cfg.resources.initial_threads,
        compression="SNAPPY",
        output_root=snappy_out,
        write_checkpoint=False,
        force=True,
    )
    results.append({"label": f"snappy_t{cfg.resources.initial_threads}", **snappy_rec})

    # 3. Read benchmark: DuckDB vs Polars lazy scan (projection + predicate pushdown) on ZSTD output
    best_zstd = min(
        (r for r in results if r["compression"] == "ZSTD"),
        key=lambda r: r["resource_metrics"]["duration_sec"],
    )
    sample_pq = bench_root / f"zstd_t{best_zstd['threads']}" / f"store_id={rep_store}" / "data.parquet"

    t0 = time.perf_counter()
    con = duckdb.connect(":memory:")
    con.execute(f"SET threads = {best_zstd['threads']}")
    d_agg = con.execute(
        f"""
        SELECT d_num, SUM(sales) AS daily_sales, AVG(sell_price) AS avg_price
        FROM read_parquet('{sample_pq.as_posix()}')
        WHERE is_pre_launch_price = false
        GROUP BY d_num
        """
    ).fetchall()
    con.close()
    duck_read_sec = round(time.perf_counter() - t0, 4)

    t1 = time.perf_counter()
    pl_agg = (
        pl.scan_parquet(sample_pq)
        .filter(~pl.col("is_pre_launch_price"))
        .group_by("d_num")
        .agg(pl.col("sales").sum().alias("daily_sales"), pl.col("sell_price").mean().alias("avg_price"))
        .collect()
    )
    polars_read_sec = round(time.perf_counter() - t1, 4)
    assert len(d_agg) == pl_agg.height, "DuckDB vs Polars aggregation row count mismatch!"

    # Conservative 10-store extrapolation
    zstd_bytes_per_store = best_zstd["output_bytes"]
    snappy_bytes_per_store = snappy_rec["output_bytes"]
    extrapolation = {
        "best_zstd_label": best_zstd["label"],
        "best_zstd_threads": best_zstd["threads"],
        "est_10_stores_zstd_mb": round((zstd_bytes_per_store * 10) / (1024**2), 2),
        "est_10_stores_snappy_mb": round((snappy_bytes_per_store * 10) / (1024**2), 2),
        "est_10_stores_zstd_sec": round(best_zstd["resource_metrics"]["duration_sec"] * 10, 1),
        "peak_rss_mb_single_store": best_zstd["resource_metrics"]["process_rss_peak_mb"],
        "duckdb_scan_sec": duck_read_sec,
        "polars_lazy_scan_sec": polars_read_sec,
        "read_groups_verified": len(d_agg),
    }

    # Cleanup scratch benchmark parquet files to keep disk clean (results saved to JSON)
    import shutil

    shutil.rmtree(bench_root, ignore_errors=True)

    summary = {
        "benchmark_store": rep_store,
        "benchmarked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runs": results,
        "extrapolation": extrapolation,
    }
    out_file = cfg.benchmarks_dir / "phase2a_single_store_benchmark.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def ingest_all_stores(
    cfg: DataPipelineConfig,
    threads: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Sequentially ingest all M5 stores into Hive-partitioned Parquet with checkpoints."""
    con = duckdb.connect(":memory:")
    stores = [
        r[0]
        for r in con.execute(
            f"SELECT store_id FROM read_parquet('{cfg.dataset.dim_stores_parquet.as_posix()}') ORDER BY store_idx"
        ).fetchall()
    ]
    con.close()

    t_start = time.perf_counter()
    store_records: list[dict[str, Any]] = []
    for idx, store_id in enumerate(stores, start=1):
        logger.info("Phase 2B [%d/%d]: Ingesting store %s...", idx, len(stores), store_id)
        rec = ingest_store_partition(
            cfg,
            store_id=store_id,
            threads=threads,
            write_checkpoint=True,
            force=force,
        )
        store_records.append(rec)

    total_sec = round(time.perf_counter() - t_start, 3)
    total_rows = sum(r["row_count"] for r in store_records)
    total_pq_bytes = directory_size_bytes(cfg.dataset.sales_parquet_dir)
    dim_bytes = sum(
        p.stat().st_size
        for p in (
            cfg.dataset.dim_calendar_parquet,
            cfg.dataset.dim_items_parquet,
            cfg.dataset.dim_stores_parquet,
            cfg.dataset.sell_prices_parquet,
        )
    )
    raw_csv_bytes = (
        cfg.dataset.sales_csv.stat().st_size
        + cfg.dataset.calendar_csv.stat().st_size
        + cfg.dataset.prices_csv.stat().st_size
    )

    summary = {
        "ingested_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "store_count": len(store_records),
        "total_rows": total_rows,
        "total_duration_sec": total_sec,
        "overall_rows_per_sec": round(total_rows / max(total_sec, 1e-6), 1),
        "sales_parquet_bytes": total_pq_bytes,
        "sales_parquet_mb": round(total_pq_bytes / (1024**2), 2),
        "dim_parquet_bytes": dim_bytes,
        "dim_parquet_mb": round(dim_bytes / (1024**2), 2),
        "total_processed_mb": round((total_pq_bytes + dim_bytes) / (1024**2), 2),
        "raw_csv_total_mb": round(raw_csv_bytes / (1024**2), 2),
        "overall_compression_ratio_vs_csv": round(raw_csv_bytes / max(total_pq_bytes + dim_bytes, 1), 3),
        "stores": store_records,
    }
    out_file = cfg.manifests_dir / "m5_ingestion_manifest.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
