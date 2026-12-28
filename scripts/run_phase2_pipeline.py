"""CLI runner for Phase 2A and Phase 2B (extract, validate, benchmark, ingest, EDA)."""

from __future__ import annotations

import argparse
import json
import sys

from optidemand.data.config import load_data_config
from optidemand.data.extract_and_validate import (
    extract_m5_zip,
    validate_source_csvs,
    write_source_manifest,
)
from optidemand.data.ingest_m5 import (
    build_dimension_tables,
    ingest_all_stores,
    run_phase2a_benchmark,
)
from optidemand.data.quality_and_eda import run_quality_audit_and_eda
from optidemand.utils.logging_config import configure_logging
from optidemand.utils.resources import take_system_snapshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OptiDemand Phase 2A/2B M5 data pipeline")
    parser.add_argument(
        "--stage",
        choices=["extract", "dims", "bench", "ingest", "eda", "all"],
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--threads", type=int, default=None, help="Override DuckDB threads for ingest.")
    parser.add_argument("--force", action="store_true", help="Re-run ignoring cached checkpoints.")
    args = parser.parse_args(argv)

    cfg = load_data_config()
    logger = configure_logging(log_file=cfg.root / "artifacts" / "phase2_pipeline.log")

    snap = take_system_snapshot(cfg.dataset.processed_dir)
    logger.info(
        "Hardware snapshot: RAM free %.2f / %.2f GB | Disk free %.2f GB | Cores %s/%s | CPU %.1f%%",
        snap.available_ram_gb,
        snap.total_ram_gb,
        snap.disk_free_gb,
        snap.physical_cores,
        snap.logical_cores,
        snap.cpu_percent,
    )

    if args.stage in ("extract", "all"):
        logger.info("=== Stage: extract & validate source ZIP/CSVs ===")
        ext_info = extract_m5_zip(cfg, force=args.force)
        schema_info = validate_source_csvs(cfg)
        manifest_path = write_source_manifest(cfg, ext_info, schema_info)
        logger.info("Source manifest written to %s", manifest_path)
        logger.info(
            "Validated: %d series x %d days = %d expected observations | %d prices | max float32 err=%.2e",
            schema_info["sales_wide"]["rows_series"],
            schema_info["sales_wide"]["day_columns_count"],
            schema_info["sales_wide"]["expected_melted_observations"],
            schema_info["sell_prices"]["rows"],
            schema_info["sell_prices"]["max_float32_rounding_error"],
        )

    if args.stage in ("dims", "bench", "ingest", "all"):
        if args.stage == "ingest" and all(
            p.exists()
            for p in (
                cfg.dataset.dim_calendar_parquet,
                cfg.dataset.dim_items_parquet,
                cfg.dataset.dim_stores_parquet,
                cfg.dataset.sell_prices_parquet,
            )
        ) and not args.force:
            logger.info("Dimension tables already exist; skipping rebuild.")
        else:
            logger.info("=== Stage: build dimension Parquet tables ===")
            dims_info = build_dimension_tables(cfg)
            logger.info("Dimensions built: %s (%.2f MB)", dims_info["dim_counts"], dims_info["output_bytes"] / 1024**2)

    chosen_threads = args.threads
    if args.stage in ("bench", "all"):
        logger.info("=== Stage: Phase 2A representative store benchmark ===")
        bench_summary = run_phase2a_benchmark(cfg)
        ext = bench_summary["extrapolation"]
        logger.info(
            "Phase 2A best ZSTD: %s | Est 10 stores: %.1f MB / %.1f s | Single-store peak RSS: %.1f MB | "
            "DuckDB read: %.3fs | Polars read: %.3fs",
            ext["best_zstd_label"],
            ext["est_10_stores_zstd_mb"],
            ext["est_10_stores_zstd_sec"],
            ext["peak_rss_mb_single_store"],
            ext["duckdb_scan_sec"],
            ext["polars_lazy_scan_sec"],
        )
        if chosen_threads is None:
            chosen_threads = int(ext["best_zstd_threads"])

    if args.stage in ("ingest", "all"):
        logger.info("=== Stage: Phase 2B full 10-store resumable ingestion (threads=%s) ===", chosen_threads)
        ingest_summary = ingest_all_stores(cfg, threads=chosen_threads, force=args.force)
        logger.info(
            "Ingestion complete: %d rows across %d stores in %.2fs (%.0f rows/s) | %.2f MB Parquet (%.2fx vs CSV)",
            ingest_summary["total_rows"],
            ingest_summary["store_count"],
            ingest_summary["total_duration_sec"],
            ingest_summary["overall_rows_per_sec"],
            ingest_summary["total_processed_mb"],
            ingest_summary["overall_compression_ratio_vs_csv"],
        )

    if args.stage in ("eda", "all"):
        logger.info("=== Stage: Phase 2B full-scale quality audit & interactive EDA ===")
        eda_summary = run_quality_audit_and_eda(cfg)
        print(json.dumps(eda_summary["ledger"], indent=2))
        logger.info("Interactive EDA report written to %s", cfg.root / eda_summary["html_report_path"])

    return 0


if __name__ == "__main__":
    sys.exit(main())
