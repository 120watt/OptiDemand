"""Phase 7B: Memory-bounded CSV/Parquet ingestion, validation & versioning for custom datasets."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from fastapi import UploadFile

from optidemand.api.errors import APIError
from optidemand.api.schemas.datasets import ColumnMapping
from optidemand.api.security import sanitize_filename
from optidemand.api.services.storage import sha256_file

ALLOWED_EXTENSIONS = (".csv", ".parquet")


@dataclass(frozen=True)
class IngestResult:
    file_format: str
    original_filename: str
    fingerprint_sha256: str
    parquet_sha256: str
    row_count: int
    unique_series_count: int
    date_min: str | None
    date_max: str | None
    column_mapping: dict[str, Any]
    validation_report: dict[str, Any]


async def stream_upload_to_disk(
    upload: UploadFile,
    dest: Path,
    max_bytes: int,
) -> tuple[str, str, int]:
    """Stream multipart UploadFile to disk with hard byte limit before any parsing."""
    raw_name = upload.filename or "upload.csv"
    clean_name = sanitize_filename(raw_name)
    lower = clean_name.lower()
    if lower.endswith(".csv"):
        fmt = "csv"
    elif lower.endswith(".parquet"):
        fmt = "parquet"
    else:
        raise APIError(400, "unsupported_format", "Only .csv and .parquet files are supported.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + f".{os.getpid()}.part")
    h = hashlib.sha256()
    total = 0
    try:
        with tmp.open("wb") as fh:
            while chunk := await upload.read(1024 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    raise APIError(
                        413,
                        "upload_too_large",
                        f"Upload exceeds limit of {max_bytes / (1024 * 1024):.1f} MB.",
                    )
                fh.write(chunk)
                h.update(chunk)
        if total == 0:
            raise APIError(400, "empty_upload", "Uploaded file is empty.")
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return fmt, clean_name, total


def _verify_file_signature(raw_path: Path, fmt: str) -> None:
    if fmt == "parquet":
        size = raw_path.stat().st_size
        if size < 12:
            raise APIError(400, "invalid_parquet", "File is too small to be a valid Parquet dataset.")
        with raw_path.open("rb") as fh:
            head = fh.read(4)
            fh.seek(-4, os.SEEK_END)
            tail = fh.read(4)
        if head != b"PAR1" or tail != b"PAR1":
            raise APIError(400, "invalid_parquet", "Parquet magic bytes (PAR1) verification failed.")
    else:
        # Check UTF-8 readability on first chunk (reject binary blobs disguised as CSV)
        with raw_path.open("rb") as fh:
            sample = fh.read(65536)
        if b"\x00" in sample:
            raise APIError(400, "invalid_csv", "CSV file contains null bytes; expected UTF-8 text.")
        try:
            sample.decode("utf-8")
        except UnicodeDecodeError as exc:
            # Allow multi-byte boundary cut at end of 64KB chunk
            if exc.end < len(sample) - 3:
                raise APIError(400, "invalid_csv", "CSV file must be valid UTF-8 text.") from exc


def ingest_and_validate_file(
    raw_path: Path,
    out_parquet: Path,
    *,
    fmt: str,
    original_filename: str,
    mapping: ColumnMapping,
    max_rows: int = 500_000,
    max_columns: int = 64,
) -> IngestResult:
    """Validate raw CSV/Parquet, build canonical sorted Parquet, and emit detailed quality report."""
    _verify_file_signature(raw_path, fmt)
    raw_sha = sha256_file(raw_path)

    if fmt == "parquet":
        try:
            pf = pq.ParquetFile(raw_path)
            n_cols = len(pf.schema_arrow.names)
            n_rows_meta = pf.metadata.num_rows
            uncompressed_bytes = sum(pf.metadata.row_group(i).total_byte_size for i in range(pf.metadata.num_row_groups))
        except Exception as exc:
            raise APIError(400, "invalid_parquet", "Failed to read Parquet file metadata.") from exc
        if n_cols > max_columns:
            raise APIError(400, "too_many_columns", f"Dataset has {n_cols} columns (max {max_columns}).")
        if n_rows_meta > max_rows:
            raise APIError(413, "too_many_rows", f"Dataset has {n_rows_meta} rows (max {max_rows}).")
        if uncompressed_bytes > 250 * 1024 * 1024:
            raise APIError(413, "decompressed_too_large", "Uncompressed Parquet size exceeds 250 MB safety bound.")
        try:
            df_raw = pl.read_parquet(raw_path)
        except Exception as exc:
            raise APIError(400, "invalid_parquet", "Failed to decode Parquet dataset.") from exc
    else:
        try:
            df_raw = pl.read_csv(raw_path, n_rows=max_rows + 1, infer_schema_length=2000, ignore_errors=False)
        except Exception as exc:
            raise APIError(400, "invalid_csv", "Failed to parse CSV file; verify UTF-8 encoding and delimiter.") from exc
        if df_raw.width > max_columns:
            raise APIError(400, "too_many_columns", f"Dataset has {df_raw.width} columns (max {max_columns}).")
        if df_raw.height > max_rows:
            raise APIError(413, "too_many_rows", f"Dataset exceeds max row limit ({max_rows}).")

    if df_raw.height == 0:
        raise APIError(400, "empty_dataset", "Uploaded dataset contains zero rows.")

    cols_available = set(df_raw.columns)
    required = {
        "date": mapping.date,
        "store_id": mapping.store_id,
        "item_id": mapping.item_id,
        "quantity": mapping.quantity,
    }
    missing_req = [f"{k} -> '{v}'" for k, v in required.items() if v not in cols_available]
    if missing_req:
        raise APIError(
            400,
            "missing_required_columns",
            f"Mapped required columns not found in file: {', '.join(missing_req)}",
            {"available_columns": sorted(cols_available)},
        )

    pdf = df_raw.to_pandas()
    raw_rows = int(len(pdf))

    # Parse dates explicitly, tracking invalid/null values
    dt_parsed = pd.to_datetime(pdf[mapping.date], errors="coerce")
    null_dates = int(pdf[mapping.date].isna().sum())
    invalid_dates = int(dt_parsed.isna().sum() - null_dates)

    # Parse quantity explicitly
    qty_raw = pd.to_numeric(pdf[mapping.quantity], errors="coerce")
    null_qty = int(pdf[mapping.quantity].isna().sum())
    invalid_qty = int(qty_raw.isna().sum() - null_qty)
    negative_qty = int((qty_raw < 0).sum())

    store_s = pdf[mapping.store_id].astype("string").str.strip()
    item_s = pdf[mapping.item_id].astype("string").str.strip()
    null_keys = int((store_s.isna() | item_s.isna() | (store_s == "") | (item_s == "")).sum())

    valid_mask = (
        dt_parsed.notna()
        & qty_raw.notna()
        & (qty_raw >= 0)
        & np.isfinite(qty_raw.fillna(0.0).to_numpy(dtype=np.float64))
        & store_s.notna()
        & item_s.notna()
        & (store_s != "")
        & (item_s != "")
    )
    dropped_rows = int((~valid_mask).sum())
    if int(valid_mask.sum()) == 0:
        raise APIError(
            400,
            "no_valid_rows",
            "No valid observations remain after validating dates, keys, and non-negative quantities.",
            {
                "null_dates": null_dates,
                "invalid_dates": invalid_dates,
                "null_quantities": null_qty,
                "invalid_quantities": invalid_qty,
                "negative_quantities": negative_qty,
                "null_keys": null_keys,
            },
        )

    canon = pd.DataFrame({
        "date": dt_parsed[valid_mask].dt.date,
        "store_id": store_s[valid_mask].astype(str),
        "item_id": item_s[valid_mask].astype(str),
        "quantity": qty_raw[valid_mask].astype(np.float64),
    })

    if mapping.price and mapping.price in cols_available:
        pr = pd.to_numeric(pdf.loc[valid_mask, mapping.price], errors="coerce")
        missing_price_rows = int((pr.isna() | (pr <= 0)).sum())
        canon["price"] = np.where(pr.notna() & (pr > 0), pr, np.nan).astype(np.float64)
        has_price = True
    else:
        missing_price_rows = int(len(canon))
        canon["price"] = np.nan
        has_price = False

    if mapping.promo and mapping.promo in cols_available:
        pm = pd.to_numeric(pdf.loc[valid_mask, mapping.promo], errors="coerce").fillna(0.0)
        canon["promo"] = (pm > 0).astype(np.int8)
        has_promo = True
    else:
        canon["promo"] = np.int8(0)
        has_promo = False

    if mapping.holiday and mapping.holiday in cols_available:
        hl = pd.to_numeric(pdf.loc[valid_mask, mapping.holiday], errors="coerce").fillna(0.0)
        canon["holiday"] = (hl > 0).astype(np.int8)
        has_holiday = True
    else:
        canon["holiday"] = np.int8(0)
        has_holiday = False

    if mapping.category and mapping.category in cols_available:
        canon["category"] = pdf.loc[valid_mask, mapping.category].fillna("UNKNOWN").astype(str).str.strip().replace("", "UNKNOWN")
        has_category = True
    else:
        canon["category"] = "GENERAL"
        has_category = False

    # Duplicate detection on (store_id, item_id, date) — aggregate quantity by sum, report explicitly
    dup_mask = canon.duplicated(subset=["store_id", "item_id", "date"], keep=False)
    duplicate_rows = int(dup_mask.sum())
    if duplicate_rows > 0:
        canon = (
            canon.groupby(["store_id", "item_id", "date"], as_index=False)
            .agg({
                "quantity": "sum",
                "price": "mean",
                "promo": "max",
                "holiday": "max",
                "category": "first",
            })
        )

    canon = canon.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
    # Count missing calendar dates strictly inside each series' own [min_date, max_date] observed span
    spans = canon.groupby(["store_id", "item_id"])["date"].agg(["min", "max", "count"])
    expected_in_span = [
        (mx - mn).days + 1 for mn, mx in zip(spans["min"], spans["max"], strict=True)
    ]
    missing_calendar_dates = int(sum(max(exp - cnt, 0) for exp, cnt in zip(expected_in_span, spans["count"], strict=True)))
    zero_sales_rows = int((canon["quantity"] == 0.0).sum())
    unique_series = int(len(spans))
    date_min = str(canon["date"].min())
    date_max = str(canon["date"].max())
    min_series_len = int(spans["count"].min())
    median_series_len = float(spans["count"].median())

    # Write canonical Parquet atomically
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_pq = out_parquet.with_suffix(f".{os.getpid()}.tmp.parquet")
    try:
        pl.from_pandas(canon).write_parquet(tmp_pq, compression="zstd")
        os.replace(tmp_pq, out_parquet)
    finally:
        if tmp_pq.exists():
            try:
                tmp_pq.unlink()
            except OSError:
                pass
    pq_sha = sha256_file(out_parquet)

    warnings: list[str] = []
    if dropped_rows > 0:
        warnings.append(f"Excluded {dropped_rows} invalid row(s) (null/invalid dates, negative/invalid qty, or blank keys).")
    if duplicate_rows > 0:
        warnings.append(f"Aggregated {duplicate_rows} duplicate (store_id, item_id, date) row(s) by summing quantity.")
    if missing_calendar_dates > 0:
        warnings.append(
            f"Detected {missing_calendar_dates} missing calendar date(s) inside series spans; "
            "kept distinct from observed zero sales (never assumed zero or confirmed stockout)."
        )
    if not has_price:
        warnings.append("No price column mapped; inventory cost simulations will use configurable default_retail_price.")
    if min_series_len < 28:
        warnings.append(
            f"Shortest series has {min_series_len} observation(s) (< 28d); ML/rolling features will apply honest fallbacks."
        )

    validation_report = {
        "raw_rows": raw_rows,
        "valid_rows_retained": int(len(canon)),
        "dropped_invalid_rows": dropped_rows,
        "null_dates": null_dates,
        "invalid_dates": invalid_dates,
        "null_quantities": null_qty,
        "invalid_quantities": invalid_qty,
        "negative_quantities": negative_qty,
        "null_or_blank_keys": null_keys,
        "duplicate_key_rows_aggregated": duplicate_rows,
        "unique_series_count": unique_series,
        "unique_stores_count": int(canon["store_id"].nunique()),
        "unique_items_count": int(canon["item_id"].nunique()),
        "date_min": date_min,
        "date_max": date_max,
        "min_series_observations": min_series_len,
        "median_series_observations": median_series_len,
        "observed_zero_sales_rows": zero_sales_rows,
        "observed_zero_sales_pct": round(zero_sales_rows / len(canon) * 100.0, 2),
        "missing_calendar_dates_in_span": missing_calendar_dates,
        "missing_price_rows": missing_price_rows,
        "optional_columns_present": {
            "price": has_price,
            "promo": has_promo,
            "holiday": has_holiday,
            "category": has_category,
        },
        "data_limitations_disclosure": (
            "Uploaded sales/demand history contains no verified on-hand inventory, confirmed stockout labels, "
            "supplier lead times, or wholesale procurement costs. Zero sales are recorded zeros, not confirmed stockouts."
        ),
        "warnings": warnings,
    }

    return IngestResult(
        file_format=fmt,
        original_filename=original_filename,
        fingerprint_sha256=raw_sha,
        parquet_sha256=pq_sha,
        row_count=int(len(canon)),
        unique_series_count=unique_series,
        date_min=date_min,
        date_max=date_max,
        column_mapping=mapping.model_dump(),
        validation_report=validation_report,
    )
