"""Phase 7B: Memory-bounded CSV/Parquet ingestion, canonical auto-mapping, validation & versioning."""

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

# Canonical optional column auto-detection aliases (matches samples/custom_dataset_schema.json)
CANONICAL_OPTIONAL_ALIASES: dict[str, tuple[str, ...]] = {
    "price": ("unit_price", "price"),
    "promo": ("promo_flag", "promo"),
    "holiday": ("holiday_flag", "holiday"),
    "category": ("category",),
    "region": ("region",),
}

FORECAST_FEATURE_USAGE_DISCLOSURE: dict[str, Any] = {
    "xgb_tweedie_features_used": [
        "lag_1", "lag_7", "lag_14", "rmean_7", "rmean_28", "rstd_28",
        "zero_prop_28", "dow", "is_weekend", "horizon_step", "group_code (store_id, category tuple)",
    ],
    "lgbm_tweedie_features_used": [
        "lag_1", "lag_7", "lag_14", "rmean_7", "rmean_28", "rstd_28",
        "zero_prop_28", "dow", "is_weekend", "horizon_step", "group_code (store_id, category tuple)",
    ],
    "preserved_not_consumed_by_custom_lgbm": ["promo", "holiday", "price", "region"],
    "preserved_not_consumed_by_custom_gbdt": ["promo", "holiday", "price", "region"],
    "inventory_cost_uses_price": True,
    "note": (
        "promo, holiday, price, and region are validated, preserved in canonical Parquet, and surfaced in EDA & causal "
        "feature tables. Retail price converts to unit cost proxy via assumed_gross_margin in inventory optimization. "
        "Custom xgb_tweedie and lgbm_tweedie do NOT currently consume promo, holiday, price, or region "
        "because future schedules are not provided at forecast origin."
    ),
}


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
                if max_bytes and total > max_bytes:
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
        with raw_path.open("rb") as fh:
            sample = fh.read(65536)
        if b"\x00" in sample:
            raise APIError(400, "invalid_csv", "CSV file contains null bytes; expected UTF-8 text.")
        try:
            sample.decode("utf-8")
        except UnicodeDecodeError as exc:
            if exc.end < len(sample) - 3:
                raise APIError(400, "invalid_csv", "CSV file must be valid UTF-8 text.") from exc


def resolve_effective_column_mapping(
    mapping: ColumnMapping,
    cols_available: set[str],
    explicit_fields: set[str] | None = None,
) -> tuple[dict[str, str | None], dict[str, Any]]:
    """Resolve optional canonical columns with explicit precedence & intentional-exclusion support.

    - Explicit value (non-null): must exist in file (raises HTTP 400 if missing).
    - Explicit `null` (field name present in `explicit_fields` with value `None`): intentionally excluded.
    - Omitted field (not in `explicit_fields`): auto-detect from `CANONICAL_OPTIONAL_ALIASES`.
    """
    exp = set(explicit_fields or ())
    effective: dict[str, str | None] = {
        "date": mapping.date,
        "store_id": mapping.store_id,
        "item_id": mapping.item_id,
        "quantity": mapping.quantity,
    }
    detected_optional: dict[str, str] = {}
    explicitly_mapped_optional: dict[str, str] = {}
    explicitly_excluded: list[str] = []
    missing_explicit_optional: list[str] = []

    for canon_field, aliases in CANONICAL_OPTIONAL_ALIASES.items():
        val = getattr(mapping, canon_field)
        if canon_field in exp:
            if val is None:
                effective[canon_field] = None
                explicitly_excluded.append(canon_field)
            elif val in cols_available:
                effective[canon_field] = val
                explicitly_mapped_optional[canon_field] = val
            else:
                missing_explicit_optional.append(f"{canon_field} -> '{val}'")
        else:
            found = next((a for a in aliases if a in cols_available), None)
            effective[canon_field] = found
            if found is not None:
                detected_optional[canon_field] = found

    if missing_explicit_optional:
        raise APIError(
            400,
            "missing_mapped_optional_columns",
            f"Explicitly mapped optional columns not found in file: {', '.join(missing_explicit_optional)}",
            {"available_columns": sorted(cols_available)},
        )

    used_source_cols = {v for v in effective.values() if v is not None}
    unmapped_file_cols = sorted(cols_available - used_source_cols)
    if not exp:
        mapping_source = "default_auto_detect"
    elif detected_optional:
        mapping_source = "explicit_with_auto_detect"
    else:
        mapping_source = "explicit_only"

    details = {
        "mapping_source": mapping_source,
        "detected_optional_columns": detected_optional,
        "explicitly_mapped_optional_columns": explicitly_mapped_optional,
        "explicitly_excluded_columns": sorted(explicitly_excluded),
        "unmapped_file_columns": unmapped_file_cols,
    }
    return effective, details


def _read_csv(path: Path, mapping: ColumnMapping, max_rows: int) -> pl.DataFrame:
    # Preserve lexical keys before inference, including leading zeros and numeric-looking dates.
    return pl.read_csv(
        path, n_rows=max_rows + 1 if max_rows else None, infer_schema_length=2000,
        schema_overrides={key: pl.String for key in (mapping.store_id, mapping.item_id, mapping.date)},
    )


def _mapped_strings(frame: pl.DataFrame, mapping: ColumnMapping) -> pl.DataFrame:
    # Native Parquet dates/timestamps have already been typed by the producer.
    columns = {mapping.date, mapping.item_id, mapping.store_id}.intersection(frame.columns)
    return frame.with_columns(
        pl.col(key).dt.strftime("%Y-%m-%d")
        if key == mapping.date and frame.schema[key].base_type() in (pl.Date, pl.Datetime)
        else pl.col(key).cast(pl.String)
        for key in columns
    )


def _calendar_dates(values: pd.Series) -> pd.Series:
    """Accept ISO dates, compact YYYYMMDD, ISO timestamps, and 4-digit-year slash dates/timestamps.

    Preserves strict rejection of 2-digit years (e.g. 01/02/25), numeric epochs, and invalid calendar
    dates (e.g. 20250230). Infers day-first vs month-first across slash rows only when unambiguous.
    """
    raw = values.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")

    # 1. Exact ISO date (YYYY-MM-DD) or compact YYYYMMDD
    iso_mask = raw.str.fullmatch(r"[0-9]{4}(?:-[0-9]{2}-[0-9]{2}|[0-9]{4})").fillna(False)
    if iso_mask.any():
        compact = raw.where(iso_mask).str.replace("-", "", regex=False)
        out = out.where(~iso_mask, pd.to_datetime(compact, format="%Y%m%d", errors="coerce"))

    # 2. 4-digit-year ISO timestamp (YYYY-MM-DD[T ]HH:MM(:SS(.fff)?)?(Z|[+-]HH:MM)?) -> calendar date
    iso_ts_pat = r"([0-9]{4}-[0-9]{2}-[0-9]{2})[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?(?:Z|[+-][0-9]{2}:[0-9]{2})?"
    iso_ts_date = raw.str.extract(f"^{iso_ts_pat}$", expand=False)
    iso_ts_mask = out.isna() & iso_ts_date.notna()
    if iso_ts_mask.any():
        out = out.where(~iso_ts_mask, pd.to_datetime(iso_ts_date, format="%Y-%m-%d", errors="coerce"))

    # 3. 4-digit-year slash date or timestamp (e.g. UCI "12/1/2010 8:26" or "12/01/2010")
    slash_pat = r"([0-9]{1,2})/([0-9]{1,2})/([0-9]{4})(?:[ T][0-9]{1,2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?)?"
    slash_parts = raw.str.extract(f"^{slash_pat}$")
    slash_mask = out.isna() & slash_parts[0].notna()
    if slash_mask.any():
        p1 = pd.to_numeric(slash_parts.loc[slash_mask, 0], errors="coerce")
        p2 = pd.to_numeric(slash_parts.loc[slash_mask, 1], errors="coerce")
        p_yr = slash_parts.loc[slash_mask, 2]
        has_dmy = bool((p1 > 12).any())
        has_mdy = bool((p2 > 12).any())
        if not (has_dmy and has_mdy):
            day_first = has_dmy and not has_mdy
            d_part = p1 if day_first else p2
            m_part = p2 if day_first else p1
            norm = (
                p_yr.astype(str)
                + "-"
                + m_part.astype(int).astype(str).str.zfill(2)
                + "-"
                + d_part.astype(int).astype(str).str.zfill(2)
            )
            parsed_slash = pd.to_datetime(norm, format="%Y-%m-%d", errors="coerce")
            out.loc[slash_mask] = parsed_slash

    return out


def ingest_and_validate_file(
    raw_path: Path,
    out_parquet: Path,
    *,
    fmt: str,
    original_filename: str,
    mapping: ColumnMapping,
    explicit_mapping_fields: set[str] | None = None,
    max_rows: int = 500_000,
    max_columns: int = 64,
) -> IngestResult:
    """Validate raw CSV/Parquet, build canonical sorted Parquet, and emit detailed quality report."""
    _verify_file_signature(raw_path, fmt)
    raw_sha = sha256_file(raw_path)
    if not max_rows and (raw_path.stat().st_size > 32 * 1024**2 or
                         (fmt == "parquet" and pq.ParquetFile(raw_path).metadata.num_rows > 500_000)):
        from optidemand.api.services.bulk import normalize

        try:
            effective, report = normalize(raw_path, out_parquet, fmt, mapping, explicit_mapping_fields, max_columns, max_rows)
        except APIError:
            raise
        except Exception as exc:
            raise APIError(422, "bulk_import_failed", "Large import failed. Check daily columns, memory and free disk space.") from exc
        report["feature_usage_disclosure"] = FORECAST_FEATURE_USAGE_DISCLOSURE
        return IngestResult(file_format=fmt, original_filename=original_filename, fingerprint_sha256=raw_sha,
                            parquet_sha256=sha256_file(out_parquet), row_count=report["valid_rows_retained"],
                            unique_series_count=report["unique_series_count"], date_min=report["date_min"],
                            date_max=report["date_max"], column_mapping=effective, validation_report=report)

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
        if max_rows and n_rows_meta > max_rows:
            raise APIError(413, "too_many_rows", f"Dataset has {n_rows_meta} rows (max {max_rows}).")
        if max_rows and uncompressed_bytes > 250 * 1024 * 1024:
            raise APIError(413, "decompressed_too_large", "Uncompressed Parquet size exceeds 250 MB safety bound.")
        try:
            df_raw = pl.read_parquet(raw_path)
        except Exception as exc:
            raise APIError(400, "invalid_parquet", "Failed to decode Parquet dataset.") from exc
    else:
        try:
            df_raw = _read_csv(raw_path, mapping or ColumnMapping(), max_rows)
        except Exception as exc:
            raise APIError(400, "invalid_csv", "Failed to parse CSV file; verify UTF-8 encoding and delimiter.") from exc
        if df_raw.width > max_columns:
            raise APIError(400, "too_many_columns", f"Dataset has {df_raw.width} columns (max {max_columns}).")
        if max_rows and df_raw.height > max_rows:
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

    eff_map, map_diag = resolve_effective_column_mapping(mapping, cols_available, explicit_mapping_fields)

    pdf = _mapped_strings(df_raw, mapping).to_pandas()
    raw_rows = int(len(pdf))

    dt_parsed = _calendar_dates(pdf[mapping.date])
    null_dates = int(pdf[mapping.date].isna().sum())
    invalid_dates = int(dt_parsed.isna().sum() - null_dates)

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
                "accepted_date_formats": [
                    "YYYY-MM-DD",
                    "YYYYMMDD",
                    "YYYY-MM-DD HH:MM[:SS] (or ISO 'T' timestamp)",
                    "M/D/YYYY [H:MM[:SS]] or D/M/YYYY [H:MM[:SS]] (4-digit year, consistent within file)",
                ],
            },
        )

    canon = pd.DataFrame({
        "date": dt_parsed[valid_mask].dt.date,
        "store_id": store_s[valid_mask].astype(str),
        "item_id": item_s[valid_mask].astype(str),
        "quantity": qty_raw[valid_mask].astype(np.float64),
    })

    price_col = eff_map["price"]
    null_price_rows = 0
    invalid_price_rows = 0
    if price_col is not None:
        raw_pr_s = pdf.loc[valid_mask, price_col]
        pr = pd.to_numeric(raw_pr_s, errors="coerce")
        null_price_rows = int(raw_pr_s.isna().sum())
        invalid_price_rows = int(((pr.isna() & raw_pr_s.notna()) | (pr <= 0) | (~np.isfinite(pr.fillna(1.0)))).sum())
        valid_price_mask = pr.notna() & np.isfinite(pr) & (pr > 0)
        missing_price_rows = int((~valid_price_mask).sum())
        canon["price"] = np.where(valid_price_mask, pr, np.nan).astype(np.float64)
        has_price = bool(valid_price_mask.any())
    else:
        missing_price_rows = int(len(canon))
        canon["price"] = np.nan
        has_price = False

    promo_col = eff_map["promo"]
    if promo_col is not None:
        pm = pd.to_numeric(pdf.loc[valid_mask, promo_col], errors="coerce").fillna(0.0)
        canon["promo"] = (pm > 0).astype(np.int8)
        has_promo = True
    else:
        canon["promo"] = np.int8(0)
        has_promo = False

    holiday_col = eff_map["holiday"]
    if holiday_col is not None:
        hl = pd.to_numeric(pdf.loc[valid_mask, holiday_col], errors="coerce").fillna(0.0)
        canon["holiday"] = (hl > 0).astype(np.int8)
        has_holiday = True
    else:
        canon["holiday"] = np.int8(0)
        has_holiday = False

    cat_col = eff_map["category"]
    if cat_col is not None:
        canon["category"] = (
            pdf.loc[valid_mask, cat_col]
            .fillna("UNKNOWN")
            .astype(str)
            .str.strip()
            .replace("", "UNKNOWN")
        )
        has_category = True
    else:
        canon["category"] = "GENERAL"
        has_category = False

    reg_col = eff_map["region"]
    if reg_col is not None:
        canon["region"] = (
            pdf.loc[valid_mask, reg_col]
            .fillna("UNKNOWN")
            .astype(str)
            .str.strip()
            .replace("", "UNKNOWN")
        )
        has_region = True
    else:
        canon["region"] = "UNKNOWN"
        has_region = False

    # Duplicate detection on (store_id, item_id, date) â€” aggregate quantity by sum, report explicitly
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
                "region": "first",
            })
        )

    if not np.isfinite(canon["quantity"]).all():
        raise APIError(422, "invalid_quantity", "Duplicate quantity totals must be finite.")
    canon = canon.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
    spans = canon.groupby(["store_id", "item_id"])["date"].agg(["min", "max", "count"])
    expected_in_span = [(mx - mn).days + 1 for mn, mx in zip(spans["min"], spans["max"], strict=True)]
    missing_calendar_dates = int(sum(max(exp - cnt, 0) for exp, cnt in zip(expected_in_span, spans["count"], strict=True)))
    zero_sales_rows = int((canon["quantity"] == 0.0).sum())
    unique_series = int(len(spans))
    date_min = str(canon["date"].min())
    date_max = str(canon["date"].max())
    min_series_len = int(spans["count"].min())
    median_series_len = float(spans["count"].median())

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
    if price_col is not None and (null_price_rows > 0 or invalid_price_rows > 0):
        warnings.append(
            f"Price column '{price_col}' had {null_price_rows} null and {invalid_price_rows} invalid/non-positive value(s); "
            "stored as NaN and replaced with median valid price or default_retail_price in cost simulations."
        )
    if not has_price:
        warnings.append("No valid prices available; inventory cost simulations will use configurable default_retail_price.")
    if map_diag["unmapped_file_columns"]:
        warnings.append(f"Unmapped file column(s) ignored: {', '.join(map_diag['unmapped_file_columns'])}.")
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
        "null_price_rows": null_price_rows,
        "invalid_or_nonpositive_price_rows": invalid_price_rows,
        "optional_columns_present": {
            "price": has_price,
            "promo": has_promo,
            "holiday": has_holiday,
            "category": has_category,
            "region": has_region,
        },
        **map_diag,
        "feature_usage_disclosure": FORECAST_FEATURE_USAGE_DISCLOSURE,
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
        column_mapping=eff_map,
        validation_report=validation_report,
    )


def preview_upload_file(
    raw_path: Path,
    *,
    fmt: str,
    original_filename: str,
    mapping: ColumnMapping | None = None,
    explicit_mapping_fields: set[str] | None = None,
    max_rows: int = 500_000,
    max_columns: int = 64,
    preview_limit: int = 10,
) -> dict[str, Any]:
    """Non-committing pre-import preview returning sample rows, inferred types, mapping & invalid-row examples.

    Never writes to the database or creates a dataset version.
    """
    _verify_file_signature(raw_path, fmt)
    file_size_bytes = int(raw_path.stat().st_size)

    if fmt == "parquet":
        try:
            with open(raw_path, "rb") as fh:
                pf = pq.ParquetFile(fh)
                n_cols = len(pf.schema_arrow.names)
                n_rows_meta = int(pf.metadata.num_rows)
                uncompressed_bytes = sum(pf.metadata.row_group(i).total_byte_size for i in range(pf.metadata.num_row_groups))
        except Exception as exc:
            raise APIError(400, "invalid_parquet", "Failed to read Parquet file metadata.") from exc
        if n_cols > max_columns:
            raise APIError(400, "too_many_columns", f"Dataset has {n_cols} columns (max {max_columns}).")
        if max_rows and n_rows_meta > max_rows:
            raise APIError(413, "too_many_rows", f"Dataset has {n_rows_meta} rows (max {max_rows}).")
        if max_rows and uncompressed_bytes > 250 * 1024 * 1024:
            raise APIError(413, "decompressed_too_large", "Uncompressed Parquet size exceeds 250 MB safety bound.")
        try:
            with open(raw_path, "rb") as fh:
                df_raw = pl.read_parquet(fh, n_rows=None if max_rows else 100_000)
        except Exception as exc:
            raise APIError(400, "invalid_parquet", "Failed to decode Parquet file contents.") from exc
        estimated_rows = n_rows_meta
    else:
        try:
            df_raw = _read_csv(raw_path, mapping or ColumnMapping(), max_rows or 99_999)
        except Exception as exc:
            raise APIError(400, "invalid_csv", "Failed to parse CSV file; verify UTF-8 encoding and delimiter.") from exc
        if df_raw.width > max_columns:
            raise APIError(400, "too_many_columns", f"Dataset has {df_raw.width} columns (max {max_columns}).")
        if max_rows and df_raw.height > max_rows:
            raise APIError(413, "too_many_rows", f"Dataset exceeds max row limit ({max_rows}).")
        estimated_rows = int(df_raw.height)
        if not max_rows and df_raw.height >= 100_000:
            estimated_rows = int(pl.scan_csv(raw_path, infer_schema=False).select(pl.len()).collect().item())

    if df_raw.height == 0:
        raise APIError(400, "empty_dataset", "Uploaded dataset contains zero rows.")

    map_obj = mapping or ColumnMapping()
    df_raw = _mapped_strings(df_raw, map_obj)
    source_columns = list(df_raw.columns)
    cols_available = set(source_columns)
    inferred_types = {c: str(df_raw.schema[c]) for c in source_columns}

    pdf = df_raw.to_pandas()

    def _json_safe(v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, (pd.Timestamp,)):
            return v.isoformat()
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            fv = float(v)
            return fv if np.isfinite(fv) else None
        try:
            if pd.isna(v):
                return None
        except (TypeError, ValueError):
            pass
        return str(v) if not isinstance(v, str) else v

    preview_head = pdf.head(preview_limit)
    preview_rows = [{str(k): _json_safe(v) for k, v in row.items()} for row in preview_head.to_dict(orient="records")]

    exp = set(explicit_mapping_fields or ())
    req_spec = {
        "date": map_obj.date,
        "store_id": map_obj.store_id,
        "item_id": map_obj.item_id,
        "quantity": map_obj.quantity,
    }
    missing_req = [k for k, v in req_spec.items() if v not in cols_available]
    eff_opt = {
        k: (getattr(map_obj, k) if k in exp else next((a for a in aliases if a in cols_available), None))
        for k, aliases in CANONICAL_OPTIONAL_ALIASES.items()
    }
    raw_combined = {**req_spec, **eff_opt}
    seen_targets: set[str] = set()
    dup_targets: list[str] = []
    for uv in raw_combined.values():
        if uv is not None:
            if uv in seen_targets and uv not in dup_targets:
                dup_targets.append(uv)
            seen_targets.add(uv)

    if missing_req:
        return {
            "preview_only": True,
            "file_format": fmt,
            "original_filename": original_filename,
            "file_size_bytes": file_size_bytes,
            "estimated_rows": estimated_rows,
            "source_columns": source_columns,
            "inferred_types": inferred_types,
            "preview_rows": preview_rows,
            "effective_mapping": raw_combined,
            "mapping_ready": False,
            "missing_required_fields": missing_req,
            "validation_summary": None,
            "sample_invalid_rows": [],
            "duplicate_mapping_targets": dup_targets,
            "feature_usage_disclosure": FORECAST_FEATURE_USAGE_DISCLOSURE,
        }

    eff_map, map_diag = resolve_effective_column_mapping(map_obj, cols_available, exp)

    dt_parsed = _calendar_dates(pdf[map_obj.date])
    null_dates = int(pdf[map_obj.date].isna().sum())
    invalid_dates = int(dt_parsed.isna().sum() - null_dates)
    qty_raw = pd.to_numeric(pdf[map_obj.quantity], errors="coerce")
    null_qty = int(pdf[map_obj.quantity].isna().sum())
    invalid_qty = int(qty_raw.isna().sum() - null_qty)
    negative_qty = int((qty_raw < 0).sum())
    store_s = pdf[map_obj.store_id].astype("string").str.strip()
    item_s = pdf[map_obj.item_id].astype("string").str.strip()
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
    bad_idxs = np.flatnonzero(~valid_mask.to_numpy())[:10]
    sample_invalid: list[dict[str, Any]] = []
    for bi in bad_idxs:
        reasons: list[str] = []
        if pd.isna(dt_parsed.iloc[bi]):
            reasons.append("invalid_or_null_date")
        if pd.isna(qty_raw.iloc[bi]):
            reasons.append("invalid_or_null_quantity")
        elif float(qty_raw.iloc[bi]) < 0:
            reasons.append("negative_quantity")
        elif not np.isfinite(float(qty_raw.iloc[bi])):
            reasons.append("nonfinite_quantity")
        if pd.isna(store_s.iloc[bi]) or store_s.iloc[bi] == "" or pd.isna(item_s.iloc[bi]) or item_s.iloc[bi] == "":
            reasons.append("blank_store_or_item")
        rec = pdf.iloc[bi].to_dict()
        sample_invalid.append({"row_number": int(bi) + 2, "reasons": reasons, "values": {str(k): _json_safe(v) for k, v in rec.items()}})

    valid_df = pd.DataFrame({
        "date": dt_parsed[valid_mask].dt.date,
        "store_id": store_s[valid_mask].astype(str),
        "item_id": item_s[valid_mask].astype(str),
        "quantity": qty_raw[valid_mask].astype(np.float64),
    })
    dup_rows = int(valid_df.duplicated(subset=["store_id", "item_id", "date"], keep=False).sum()) if len(valid_df) > 0 else 0
    zero_rows = 0
    missing_cal = 0
    if len(valid_df) > 0:
        # Match canonical ingestion: aggregate duplicate (store_id, item_id, date) keys before counting zeros/gaps.
        agg_df = valid_df.groupby(["store_id", "item_id", "date"], as_index=False)["quantity"].sum()
        zero_rows = int((agg_df["quantity"] == 0.0).sum())
        spans = agg_df.groupby(["store_id", "item_id"])["date"].agg(["min", "max", "count"])
        missing_cal = int(sum(max((mx - mn).days + 1 - cnt, 0) for mn, mx, cnt in zip(spans["min"], spans["max"], spans["count"], strict=True)))

    invalid_price_rows = 0
    null_price_rows = 0
    if eff_map["price"] is not None and len(valid_df) > 0:
        rps = pdf.loc[valid_mask, eff_map["price"]]
        pr = pd.to_numeric(rps, errors="coerce")
        null_price_rows = int(rps.isna().sum())
        invalid_price_rows = int(((pr.isna() & rps.notna()) | (pr <= 0) | (~np.isfinite(pr.fillna(1.0)))).sum())

    return {
        "preview_only": True,
        "file_format": fmt,
        "original_filename": original_filename,
        "file_size_bytes": file_size_bytes,
        "estimated_rows": estimated_rows,
        "source_columns": source_columns,
        "inferred_types": inferred_types,
        "preview_rows": preview_rows,
        "effective_mapping": eff_map,
        **map_diag,
        "mapping_ready": len(dup_targets) == 0 and int(valid_mask.sum()) > 0,
        "missing_required_fields": [],
        "duplicate_mapping_targets": dup_targets,
        "validation_summary": {
            "raw_rows": int(len(pdf)),
            "accepted_rows": int(valid_mask.sum()),
            "rejected_rows": int((~valid_mask).sum()),
            "null_dates": null_dates,
            "invalid_dates": invalid_dates,
            "null_quantities": null_qty,
            "invalid_quantities": invalid_qty,
            "negative_quantities": negative_qty,
            "null_or_blank_keys": null_keys,
            "duplicate_key_rows_to_aggregate": dup_rows,
            "observed_zero_sales_rows": zero_rows,
            "missing_calendar_dates_in_span": missing_cal,
            "null_price_rows": null_price_rows,
            "invalid_or_nonpositive_price_rows": invalid_price_rows,
        },
        "sample_invalid_rows": sample_invalid,
        "feature_usage_disclosure": FORECAST_FEATURE_USAGE_DISCLOSURE,
    }
