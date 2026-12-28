"""Unit and small-fixture integration tests for Phase 1 and Phase 2A/2B data pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import duckdb
import polars as pl
import pytest

from optidemand.data.config import (
    BenchmarkConfig,
    DataPipelineConfig,
    EdaConfig,
    M5DatasetConfig,
    ParquetConfig,
    ResourcesConfig,
    load_data_config,
)
from optidemand.data.extract_and_validate import (
    REQUIRED_CALENDAR_COLS,
    REQUIRED_PRICES_COLS,
    REQUIRED_SALES_ID_COLS,
    parse_d_columns,
)
from optidemand.data.ingest_m5 import build_dimension_tables, ingest_all_stores
from optidemand.utils.resources import ResourceMonitor, compute_safe_budget


def test_parse_d_columns_accepts_contiguous() -> None:
    header = list(REQUIRED_SALES_ID_COLS) + [f"d_{i}" for i in range(1, 11)]
    assert parse_d_columns(header) == list(range(1, 11))


def test_parse_d_columns_rejects_gap_or_lex_order() -> None:
    bad_order = list(REQUIRED_SALES_ID_COLS) + ["d_1", "d_10", "d_2"]
    with pytest.raises(ValueError, match="not contiguous"):
        parse_d_columns(bad_order)

    bad_name = list(REQUIRED_SALES_ID_COLS) + ["day_1", "day_2"]
    with pytest.raises(ValueError, match="Malformed"):
        parse_d_columns(bad_name)


def test_load_data_config_uses_relative_root() -> None:
    cfg = load_data_config()
    assert cfg.dataset.expected_source_observations == 59_181_090
    assert cfg.dataset.raw_zip.is_absolute()
    assert cfg.parquet.compression == "ZSTD"


def test_resource_monitor_and_safe_budget(tmp_path: Path) -> None:
    with ResourceMonitor("unit_test_stage", sample_interval_sec=0.05, temp_dir=tmp_path) as mon:
        _ = sum(i * i for i in range(20_000))
        mon.set_work_counts(processed_rows=1000, input_bytes=2000, output_bytes=500)

    assert mon.metrics.duration_sec > 0
    assert mon.metrics.process_rss_peak_mb >= mon.metrics.process_rss_start_mb > 0
    assert mon.metrics.compression_ratio == 4.0
    assert mon.metrics.rows_per_sec > 0

    budget = compute_safe_budget(tmp_path, min_free_ram_gb=0.1, min_free_disk_gb=0.1)
    assert budget.threads >= 1
    assert budget.duckdb_memory_limit_gb >= 1.0

    with pytest.raises(MemoryError, match="Unsafe memory pressure"):
        compute_safe_budget(tmp_path, min_free_ram_gb=9999.0, min_free_disk_gb=0.1)


def _make_mini_m5_fixture(tmp_path: Path) -> DataPipelineConfig:
    """Create a tiny valid M5 fixture: 2 stores x 3 items x 12 days."""
    ext = tmp_path / "data" / "raw" / "m5"
    ext.mkdir(parents=True)

    days = 12
    # calendar.csv: 2 weeks (wm_yr_wk 11101 for d_1..d_7, 11102 for d_8..d_12)
    with (ext / "calendar.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(REQUIRED_CALENDAR_COLS)
        for d in range(1, days + 1):
            wk = 11101 if d <= 7 else 11102
            wday = ((d - 1) % 7) + 1
            snap_ca = 1 if d in (1, 2) else 0
            snap_tx = 1 if d == 3 else 0
            w.writerow([
                f"2011-01-{d:02d}", wk, "Saturday", wday, 1, 2011, f"d_{d}",
                "TestEvent" if d == 5 else "", "Cultural" if d == 5 else "",
                "", "", snap_ca, snap_tx, 0,
            ])

    # sales_train_evaluation.csv: 2 stores (CA_1, TX_1), 3 items
    # Note: TX_1 item C is pre-launch in week 11101 (no price, 0 sales), active in week 11102
    with (ext / "sales_train_evaluation.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(list(REQUIRED_SALES_ID_COLS) + [f"d_{i}" for i in range(1, days + 1)])
        rows = [
            ("ITEM_A_CA_1", "ITEM_A", "FOODS_1", "FOODS", "CA_1", "CA", [2, 0, 3, 1, 0, 4, 2, 1, 0, 5, 2, 1]),
            ("ITEM_B_CA_1", "ITEM_B", "HOBBIES_1", "HOBBIES", "CA_1", "CA", [0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 1, 0]),
            ("ITEM_C_TX_1", "ITEM_C", "HOUSEHOLD_1", "HOUSEHOLD", "TX_1", "TX", [0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 2, 0]),
        ]
        for rid, item, dept, cat, store, state, vals in rows:
            w.writerow([rid, item, dept, cat, store, state] + vals)

    # sell_prices.csv: ITEM_B launched week 11102 (pre-launch week 11101), ITEM_C launched week 11102
    with (ext / "sell_prices.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(REQUIRED_PRICES_COLS)
        w.writerow(["CA_1", "ITEM_A", 11101, 2.50])
        w.writerow(["CA_1", "ITEM_A", 11102, 2.75])
        w.writerow(["CA_1", "ITEM_B", 11102, 4.99])
        w.writerow(["TX_1", "ITEM_C", 11102, 9.50])

    return DataPipelineConfig(
        root=tmp_path,
        dataset=M5DatasetConfig(
            name="mini-m5",
            raw_zip=tmp_path / "data" / "raw" / "unused.zip",
            extracted_dir=ext,
            processed_dir=tmp_path / "data" / "processed" / "m5",
            duckdb_temp_dir=tmp_path / "data" / "interim" / "duckdb_tmp",
            checkpoints_dir=tmp_path / "data" / "interim" / "checkpoints",
            sales_file="sales_train_evaluation.csv",
            calendar_file="calendar.csv",
            prices_file="sell_prices.csv",
            expected_stores=2,
            expected_items=3,
            expected_series=3,
            expected_days=days,
            expected_source_observations=3 * days,
            holdout_days=4,
        ),
        parquet=ParquetConfig(compression="ZSTD", compression_level=3, row_group_size=1024, partition_by="store_id"),
        resources=ResourcesConfig(
            min_free_ram_gb=0.1,
            min_free_disk_gb=0.1,
            max_duckdb_memory_gb=1.0,
            duckdb_ram_fraction=0.25,
            initial_threads=2,
            max_threads=2,
            sample_interval_sec=0.05,
        ),
        benchmark=BenchmarkConfig(representative_store="CA_1", dev_store_subset_items=2, thread_sweep=(1, 2)),
        eda=EdaConfig(output_dir=tmp_path / "artifacts" / "eda", report_filename="test.html", sample_series_count=2),
    )


def test_mini_m5_ingest_chronology_prelaunch_and_resumability(tmp_path: Path) -> None:
    cfg = _make_mini_m5_fixture(tmp_path)
    dims = build_dimension_tables(cfg)
    assert dims["dim_counts"] == {"calendar": 12, "items": 3, "stores": 2, "sell_prices": 4}

    res1 = ingest_all_stores(cfg, threads=2, force=False)
    assert res1["total_rows"] == 36
    assert res1["store_count"] == 2
    assert all(not s["skipped_cached"] for s in res1["stores"])

    # Re-run should hit checkpoints and skip both stores
    res2 = ingest_all_stores(cfg, threads=2, force=False)
    assert all(s["skipped_cached"] for s in res2["stores"])

    # Verify strict integer day ordering (no lexicographical d_1, d_10, d_2 bug!)
    con = duckdb.connect(":memory:")
    sales_glob = (cfg.dataset.sales_parquet_dir / "*" / "*.parquet").as_posix()
    df_c = con.execute(
        f"""
        SELECT s.d_num, s.sales, s.is_pre_launch_price, s.is_pre_launch_first_sale,
               s.is_price_missing_post_launch, s.snap_active, i.item_id
        FROM read_parquet('{sales_glob}', hive_partitioning=true) s
        JOIN read_parquet('{cfg.dataset.dim_items_parquet.as_posix()}') i ON s.item_idx = i.item_idx
        WHERE s.store_id = 'TX_1' AND i.item_id = 'ITEM_C'
        ORDER BY s.d_num
        """
    ).fetchall()
    con.close()

    assert [r[0] for r in df_c] == list(range(1, 13))
    # Days 1..7 pre-launch (no price), days 8..12 post-launch (priced)
    assert [r[2] for r in df_c] == [True] * 7 + [False] * 5
    # First non-zero sale is day 9 (sales=3), so days 1..8 pre_launch_first_sale=True
    assert [r[3] for r in df_c] == [True] * 8 + [False] * 4
    # No missing price post-launch
    assert all(not r[4] for r in df_c)
    # TX SNAP only active on d_3
    assert [r[5] for r in df_c] == [False, False, True] + [False] * 9

    # Cross-check Polars lazy read
    pl_sum = (
        pl.scan_parquet(str(cfg.dataset.sales_parquet_dir / "*" / "*.parquet"), hive_partitioning=True)
        .select(pl.col("sales").cast(pl.Int64).sum())
        .collect()
        .item()
    )
    assert pl_sum == 21 + 4 + 6  # exact sum of fixture rows
    manifest_file = cfg.manifests_dir / "m5_ingestion_manifest.json"
    assert json.loads(manifest_file.read_text(encoding="utf-8"))["total_rows"] == 36


def test_unpivot_include_nulls_catches_missing_sales_value(tmp_path: Path) -> None:
    cfg = _make_mini_m5_fixture(tmp_path)
    # Inject a blank/NULL cell in CA_1 ITEM_A day 3
    sales_csv = cfg.dataset.sales_csv
    text = sales_csv.read_text(encoding="utf-8").replace("2,0,3,1,0", "2,0,,1,0")
    sales_csv.write_text(text, encoding="utf-8")

    build_dimension_tables(cfg)
    with pytest.raises(AssertionError, match="Null sales found"):
        ingest_all_stores(cfg, threads=2, force=True)

