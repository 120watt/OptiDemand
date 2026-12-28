"""Safe ZIP validation, extraction, checksum manifest, and source CSV schema checks."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
import time
import zipfile
from pathlib import Path
from typing import Any

import duckdb

from optidemand.data.config import DataPipelineConfig
from optidemand.utils.resources import ResourceMonitor, compute_safe_budget

logger = logging.getLogger("optidemand.data.validate")

REQUIRED_SALES_ID_COLS = ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id")
REQUIRED_CALENDAR_COLS = (
    "date",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "d",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
)
REQUIRED_PRICES_COLS = ("store_id", "item_id", "wm_yr_wk", "sell_price")
_D_COL_RE = re.compile(r"^d_(\d+)$")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest().upper()


def parse_d_columns(header: list[str]) -> list[int]:
    """Validate and return sequential integer day numbers from `d_1..d_N` header columns."""
    d_cols = header[len(REQUIRED_SALES_ID_COLS) :]
    if tuple(header[: len(REQUIRED_SALES_ID_COLS)]) != REQUIRED_SALES_ID_COLS:
        raise ValueError(
            f"Unexpected sales leading columns: {header[: len(REQUIRED_SALES_ID_COLS)]}"
        )
    if not d_cols:
        raise ValueError("No day columns (d_1..d_N) found in sales CSV header.")
    nums: list[int] = []
    for col in d_cols:
        match = _D_COL_RE.match(col)
        if not match:
            raise ValueError(f"Malformed day column name: {col!r}")
        nums.append(int(match.group(1)))
    expected = list(range(1, len(nums) + 1))
    if nums != expected:
        raise ValueError(
            f"Day columns are not contiguous 1..{len(nums)}: "
            f"first={nums[:5]}, last={nums[-5:]}"
        )
    return nums


def extract_m5_zip(cfg: DataPipelineConfig, force: bool = False) -> dict[str, Any]:
    """Validate ZIP CRC integrity and extract the required M5 CSV files idempotently."""
    zip_path = cfg.dataset.raw_zip
    if not zip_path.exists():
        raise FileNotFoundError(f"Official M5 ZIP not found at: {zip_path}")

    target_files = [
        cfg.dataset.sales_file,
        cfg.dataset.calendar_file,
        cfg.dataset.prices_file,
    ]
    out_dir = cfg.dataset.extracted_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    with ResourceMonitor("extract_m5_zip", sample_interval_sec=cfg.resources.sample_interval_sec) as mon:
        zip_bytes = zip_path.stat().st_size
        zip_sha = sha256_file(zip_path)
        extracted_info: list[dict[str, Any]] = []
        total_out = 0

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            missing = [f for f in target_files if f not in names]
            if missing:
                raise ValueError(f"M5 ZIP missing required entries: {missing}. Present: {sorted(names)}")

            bad_crc = zf.testzip()
            if bad_crc is not None:
                raise zipfile.BadZipFile(f"Corrupt ZIP entry detected (CRC failed): {bad_crc}")

            for member in target_files:
                info = zf.getinfo(member)
                dst = out_dir / member
                if force or not dst.exists() or dst.stat().st_size != info.file_size:
                    logger.info("Extracting %s (%.2f MB)...", member, info.file_size / (1024**2))
                    with zf.open(info, "r") as src_fh, dst.open("wb") as dst_fh:
                        while buf := src_fh.read(4 * 1024 * 1024):
                            dst_fh.write(buf)
                    status = "extracted"
                else:
                    logger.info("Reusing existing %s (size matches ZIP entry).", member)
                    status = "cached"
                file_sha = sha256_file(dst)
                total_out += dst.stat().st_size
                extracted_info.append(
                    {
                        "file": member,
                        "bytes": dst.stat().st_size,
                        "compressed_bytes": info.compress_size,
                        "sha256": file_sha,
                        "status": status,
                    }
                )

            all_entries = [
                {"name": i.filename, "bytes": i.file_size, "compressed_bytes": i.compress_size}
                for i in zf.infolist()
            ]

        mon.set_work_counts(
            processed_rows=len(target_files),
            input_bytes=zip_bytes,
            output_bytes=total_out,
        )

    return {
        "zip_file": zip_path.name,
        "zip_bytes": zip_bytes,
        "zip_sha256": zip_sha,
        "zip_crc_ok": True,
        "all_zip_entries": all_entries,
        "extracted_files": extracted_info,
        "resource_metrics": mon.metrics.to_dict(),
    }


def validate_source_csvs(cfg: DataPipelineConfig) -> dict[str, Any]:
    """Validate schemas, keys, dates, and value bounds across raw M5 CSVs without full melt."""
    budget = compute_safe_budget(
        cfg.dataset.duckdb_temp_dir,
        min_free_ram_gb=cfg.resources.min_free_ram_gb,
        min_free_disk_gb=cfg.resources.min_free_disk_gb,
        max_duckdb_memory_gb=cfg.resources.max_duckdb_memory_gb,
        duckdb_ram_fraction=cfg.resources.duckdb_ram_fraction,
        max_threads=cfg.resources.max_threads,
    )
    cfg.dataset.duckdb_temp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sales header check via csv reader (zero full load)
    with cfg.dataset.sales_csv.open("r", encoding="utf-8", newline="") as fh:
        sales_header = next(csv.reader(fh))
    d_nums = parse_d_columns(sales_header)

    # 2. Calendar & Prices headers
    with cfg.dataset.calendar_csv.open("r", encoding="utf-8", newline="") as fh:
        cal_header = next(csv.reader(fh))
    if tuple(cal_header) != REQUIRED_CALENDAR_COLS:
        raise ValueError(f"Unexpected calendar columns: {cal_header}")

    with cfg.dataset.prices_csv.open("r", encoding="utf-8", newline="") as fh:
        price_header = next(csv.reader(fh))
    if tuple(price_header) != REQUIRED_PRICES_COLS:
        raise ValueError(f"Unexpected sell_prices columns: {price_header}")

    with ResourceMonitor(
        "validate_source_csvs",
        sample_interval_sec=cfg.resources.sample_interval_sec,
        temp_dir=cfg.dataset.duckdb_temp_dir,
    ) as mon:
        con = duckdb.connect(database=":memory:")
        try:
            con.execute(f"SET memory_limit = '{budget.duckdb_memory_limit_gb}GB'")
            con.execute(f"SET threads = {budget.threads}")
            con.execute(f"SET temp_directory = '{cfg.dataset.duckdb_temp_dir.as_posix()}'")

            sales_path = cfg.dataset.sales_csv.as_posix()
            cal_path = cfg.dataset.calendar_csv.as_posix()
            prices_path = cfg.dataset.prices_csv.as_posix()

            sales_meta = con.execute(
                f"""
                WITH wide AS (
                    SELECT id, item_id, dept_id, cat_id, store_id, state_id
                    FROM read_csv_auto('{sales_path}', header=true, sample_size=1024)
                )
                SELECT
                    COUNT(*) AS row_count,
                    COUNT(DISTINCT id) AS distinct_ids,
                    COUNT(DISTINCT (store_id || '|' || item_id)) AS distinct_store_item,
                    COUNT(DISTINCT store_id) AS distinct_stores,
                    COUNT(DISTINCT item_id) AS distinct_items,
                    COUNT(DISTINCT dept_id) AS distinct_depts,
                    COUNT(DISTINCT cat_id) AS distinct_cats,
                    COUNT(DISTINCT state_id) AS distinct_states,
                    SUM(CASE WHEN id IS NULL OR item_id IS NULL OR store_id IS NULL THEN 1 ELSE 0 END) AS null_keys
                FROM wide
                """
            ).fetchone()

            stores_list = [
                r[0]
                for r in con.execute(
                    f"""
                    SELECT DISTINCT store_id
                    FROM read_csv_auto('{sales_path}', header=true, sample_size=1024)
                    ORDER BY store_id
                    """
                ).fetchall()
            ]
            store_counts = dict(
                con.execute(
                    f"""
                    SELECT store_id, COUNT(*)
                    FROM read_csv_auto('{sales_path}', header=true, sample_size=1024)
                    GROUP BY store_id ORDER BY store_id
                    """
                ).fetchall()
            )
            cats_list = [
                r[0]
                for r in con.execute(
                    f"""
                    SELECT DISTINCT cat_id
                    FROM read_csv_auto('{sales_path}', header=true, sample_size=1024)
                    ORDER BY cat_id
                    """
                ).fetchall()
            ]
            depts_list = [
                r[0]
                for r in con.execute(
                    f"""
                    SELECT DISTINCT dept_id
                    FROM read_csv_auto('{sales_path}', header=true, sample_size=1024)
                    ORDER BY dept_id
                    """
                ).fetchall()
            ]

            # Calendar checks
            cal_meta = con.execute(
                f"""
                WITH cal AS (
                    SELECT
                        CAST(date AS DATE) AS dt,
                        CAST(wm_yr_wk AS INTEGER) AS wm_yr_wk,
                        CAST(REPLACE(d, 'd_', '') AS INTEGER) AS d_num,
                        d,
                        event_name_1,
                        event_name_2,
                        snap_CA, snap_TX, snap_WI
                    FROM read_csv_auto('{cal_path}', header=true)
                )
                SELECT
                    COUNT(*) AS row_count,
                    COUNT(DISTINCT dt) AS distinct_dates,
                    MIN(dt) AS min_date,
                    MAX(dt) AS max_date,
                    DATEDIFF('day', MIN(dt), MAX(dt)) + 1 AS span_days,
                    MIN(d_num) AS min_d,
                    MAX(d_num) AS max_d,
                    COUNT(DISTINCT d_num) AS distinct_d,
                    MIN(wm_yr_wk) AS min_wk,
                    MAX(wm_yr_wk) AS max_wk,
                    SUM(CASE WHEN event_name_1 IS NOT NULL THEN 1 ELSE 0 END) AS days_with_event1,
                    SUM(CASE WHEN event_name_2 IS NOT NULL THEN 1 ELSE 0 END) AS days_with_event2
                FROM cal
                """
            ).fetchone()
            cal_eval_end = con.execute(
                f"""
                SELECT CAST(date AS DATE)
                FROM read_csv_auto('{cal_path}', header=true)
                WHERE d = 'd_{len(d_nums)}'
                """
            ).fetchone()[0]

            # Sell prices checks
            price_meta = con.execute(
                f"""
                WITH p AS (
                    SELECT
                        store_id,
                        item_id,
                        CAST(wm_yr_wk AS INTEGER) AS wm_yr_wk,
                        CAST(sell_price AS DOUBLE) AS sell_price_f64,
                        CAST(sell_price AS FLOAT) AS sell_price_f32
                    FROM read_csv_auto('{prices_path}', header=true)
                )
                SELECT
                    COUNT(*) AS row_count,
                    SUM(CASE WHEN sell_price_f64 IS NULL THEN 1 ELSE 0 END) AS null_prices,
                    SUM(CASE WHEN sell_price_f64 <= 0 THEN 1 ELSE 0 END) AS non_positive_prices,
                    MIN(sell_price_f64) AS min_price,
                    MAX(sell_price_f64) AS max_price,
                    MAX(ABS(sell_price_f64 - CAST(sell_price_f32 AS DOUBLE))) AS max_f32_err,
                    MIN(wm_yr_wk) AS min_wk,
                    MAX(wm_yr_wk) AS max_wk,
                    COUNT(DISTINCT wm_yr_wk) AS distinct_wks,
                    COUNT(DISTINCT store_id) AS distinct_stores,
                    COUNT(DISTINCT item_id) AS distinct_items,
                    COUNT(*) - COUNT(DISTINCT (store_id || '|' || item_id || '|' || CAST(wm_yr_wk AS VARCHAR))) AS dup_keys
                FROM p
                """
            ).fetchone()
        finally:
            con.close()

        mon.set_work_counts(
            processed_rows=int(sales_meta[0]) + int(cal_meta[0]) + int(price_meta[0]),
            input_bytes=(
                cfg.dataset.sales_csv.stat().st_size
                + cfg.dataset.calendar_csv.stat().st_size
                + cfg.dataset.prices_csv.stat().st_size
            ),
            output_bytes=0,
        )

    assert sales_meta[0] == sales_meta[1] == sales_meta[2], "Duplicate id or (store_id, item_id) in sales!"
    assert sales_meta[8] == 0, "Null key columns found in sales CSV!"
    assert cal_meta[0] == cal_meta[1] == cal_meta[4], "Calendar dates have gaps or duplicates!"
    assert cal_meta[5] == 1 and cal_meta[6] == cal_meta[0] and cal_meta[7] == cal_meta[0], "Calendar d_num non-contiguous!"
    assert price_meta[1] == 0, "Null sell_price entries found!"
    assert price_meta[2] == 0, "Non-positive sell_price entries found!"
    assert price_meta[11] == 0, "Duplicate (store_id, item_id, wm_yr_wk) keys in sell_prices!"
    assert float(price_meta[5]) < 1e-4, (
        f"FLOAT32 sell_price rounding error too high: {price_meta[5]} (limit: 1e-4)"
    )

    return {
        "validated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sales_wide": {
            "rows_series": int(sales_meta[0]),
            "distinct_ids": int(sales_meta[1]),
            "distinct_store_item": int(sales_meta[2]),
            "distinct_stores": int(sales_meta[3]),
            "distinct_items": int(sales_meta[4]),
            "distinct_depts": int(sales_meta[5]),
            "distinct_cats": int(sales_meta[6]),
            "distinct_states": int(sales_meta[7]),
            "null_keys": int(sales_meta[8]),
            "day_columns_count": len(d_nums),
            "day_min": d_nums[0],
            "day_max": d_nums[-1],
            "expected_melted_observations": int(sales_meta[0]) * len(d_nums),
            "stores": stores_list,
            "series_per_store": store_counts,
            "categories": cats_list,
            "departments": depts_list,
        },
        "calendar": {
            "rows": int(cal_meta[0]),
            "min_date": str(cal_meta[2]),
            "max_date": str(cal_meta[3]),
            "eval_end_date": str(cal_eval_end),
            "span_days": int(cal_meta[4]),
            "min_d_num": int(cal_meta[5]),
            "max_d_num": int(cal_meta[6]),
            "min_wm_yr_wk": int(cal_meta[8]),
            "max_wm_yr_wk": int(cal_meta[9]),
            "days_with_event1": int(cal_meta[10]),
            "days_with_event2": int(cal_meta[11]),
            "gaps_or_duplicates": False,
        },
        "sell_prices": {
            "rows": int(price_meta[0]),
            "null_prices": int(price_meta[1]),
            "non_positive_prices": int(price_meta[2]),
            "min_price": float(price_meta[3]),
            "max_price": float(price_meta[4]),
            "max_float32_rounding_error": float(price_meta[5]),
            "min_wm_yr_wk": int(price_meta[6]),
            "max_wm_yr_wk": int(price_meta[7]),
            "distinct_wks": int(price_meta[8]),
            "distinct_stores": int(price_meta[9]),
            "distinct_items": int(price_meta[10]),
            "duplicate_keys": int(price_meta[11]),
        },
        "resource_metrics": mon.metrics.to_dict(),
    }


def write_source_manifest(cfg: DataPipelineConfig, extract_info: dict[str, Any], schema_info: dict[str, Any]) -> Path:
    manifest = {
        "dataset_name": cfg.dataset.name,
        "provenance": "Official Kaggle M5 Forecasting Accuracy ZIP (manually downloaded after accepting competition rules; verified CRC + SHA-256).",
        "redistribution_note": "Raw Kaggle M5 CSVs and processed full Parquet files are excluded from Git. Users must accept Kaggle competition rules to download.",
        "extraction": extract_info,
        "schema_validation": schema_info,
    }
    out_path = cfg.manifests_dir / "m5_source_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path
