"""Typed configuration loader for the M5 data pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from optidemand.utils.logging_config import get_project_root


@dataclass(frozen=True)
class M5DatasetConfig:
    name: str
    raw_zip: Path
    extracted_dir: Path
    processed_dir: Path
    duckdb_temp_dir: Path
    checkpoints_dir: Path
    sales_file: str
    calendar_file: str
    prices_file: str
    expected_stores: int
    expected_items: int
    expected_series: int
    expected_days: int
    expected_source_observations: int
    holdout_days: int

    @property
    def sales_csv(self) -> Path:
        return self.extracted_dir / self.sales_file

    @property
    def calendar_csv(self) -> Path:
        return self.extracted_dir / self.calendar_file

    @property
    def prices_csv(self) -> Path:
        return self.extracted_dir / self.prices_file

    @property
    def sales_parquet_dir(self) -> Path:
        return self.processed_dir / "sales_full"

    @property
    def dim_calendar_parquet(self) -> Path:
        return self.processed_dir / "dim_calendar.parquet"

    @property
    def dim_items_parquet(self) -> Path:
        return self.processed_dir / "dim_items.parquet"

    @property
    def dim_stores_parquet(self) -> Path:
        return self.processed_dir / "dim_stores.parquet"

    @property
    def sell_prices_parquet(self) -> Path:
        return self.processed_dir / "sell_prices.parquet"


@dataclass(frozen=True)
class ParquetConfig:
    compression: str
    compression_level: int
    row_group_size: int
    partition_by: str


@dataclass(frozen=True)
class ResourcesConfig:
    min_free_ram_gb: float
    min_free_disk_gb: float
    max_duckdb_memory_gb: float
    duckdb_ram_fraction: float
    initial_threads: int
    max_threads: int
    sample_interval_sec: float


@dataclass(frozen=True)
class BenchmarkConfig:
    representative_store: str
    dev_store_subset_items: int
    thread_sweep: tuple[int, ...]


@dataclass(frozen=True)
class EdaConfig:
    output_dir: Path
    report_filename: str
    sample_series_count: int


@dataclass(frozen=True)
class DataPipelineConfig:
    root: Path
    dataset: M5DatasetConfig
    parquet: ParquetConfig
    resources: ResourcesConfig
    benchmark: BenchmarkConfig
    eda: EdaConfig

    @property
    def manifests_dir(self) -> Path:
        return self.root / "artifacts" / "manifests"

    @property
    def benchmarks_dir(self) -> Path:
        return self.root / "artifacts" / "benchmarks"


def _resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p).resolve()


def load_data_config(config_path: Path | None = None) -> DataPipelineConfig:
    """Load `configs/data_m5.yaml` resolving relative paths against project root."""
    root = get_project_root()
    path = config_path if config_path is not None else root / "configs" / "data_m5.yaml"
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))

    ds = raw["dataset"]
    pq = raw["parquet"]
    rs = raw["resources"]
    bm = raw["benchmark"]
    ed = raw["eda"]

    return DataPipelineConfig(
        root=root,
        dataset=M5DatasetConfig(
            name=ds["name"],
            raw_zip=_resolve(root, ds["raw_zip"]),
            extracted_dir=_resolve(root, ds["extracted_dir"]),
            processed_dir=_resolve(root, ds["processed_dir"]),
            duckdb_temp_dir=_resolve(root, ds["duckdb_temp_dir"]),
            checkpoints_dir=_resolve(root, ds["checkpoints_dir"]),
            sales_file=ds["sales_file"],
            calendar_file=ds["calendar_file"],
            prices_file=ds["prices_file"],
            expected_stores=int(ds["expected_stores"]),
            expected_items=int(ds["expected_items"]),
            expected_series=int(ds["expected_series"]),
            expected_days=int(ds["expected_days"]),
            expected_source_observations=int(ds["expected_source_observations"]),
            holdout_days=int(ds["holdout_days"]),
        ),
        parquet=ParquetConfig(
            compression=str(pq["compression"]).upper(),
            compression_level=int(pq["compression_level"]),
            row_group_size=int(pq["row_group_size"]),
            partition_by=str(pq["partition_by"]),
        ),
        resources=ResourcesConfig(
            min_free_ram_gb=float(rs["min_free_ram_gb"]),
            min_free_disk_gb=float(rs["min_free_disk_gb"]),
            max_duckdb_memory_gb=float(rs["max_duckdb_memory_gb"]),
            duckdb_ram_fraction=float(rs["duckdb_ram_fraction"]),
            initial_threads=int(rs["initial_threads"]),
            max_threads=int(rs["max_threads"]),
            sample_interval_sec=float(rs["sample_interval_sec"]),
        ),
        benchmark=BenchmarkConfig(
            representative_store=str(bm["representative_store"]),
            dev_store_subset_items=int(bm["dev_store_subset_items"]),
            thread_sweep=tuple(int(t) for t in bm["thread_sweep"]),
        ),
        eda=EdaConfig(
            output_dir=_resolve(root, ed["output_dir"]),
            report_filename=str(ed["report_filename"]),
            sample_series_count=int(ed["sample_series_count"]),
        ),
    )
