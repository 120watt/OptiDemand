"""Phase 7C/8A: Filter-aware EDA, Checkpoint-1 patterns, SKU series, quality examples & causal features."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from dataclasses import dataclass
from datetime import date as _date
from datetime import timedelta as _timedelta
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    from optidemand.api.services.forecasting import ArtifactBundle

import numpy as np
import pandas as pd

from optidemand.api.errors import APIError
from optidemand.api.security import neutralize_csv_cell
from optidemand.api.services.storage import sha256_file


def _parse_csv_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _parse_iso_calendar_date(raw: str, field_name: str) -> pd.Timestamp:
    """Strictly parse YYYY-MM-DD calendar date within pandas nanosecond bounds."""
    text = raw.strip()
    if not _ISO_DATE_RE.match(text):
        raise APIError(422, "invalid_date_filter", f"Invalid {field_name}: '{raw}'. Use YYYY-MM-DD format.")
    try:
        d = _date.fromisoformat(text)
        if not (1900 <= d.year <= 2200):
            raise ValueError("Year must be between 1900 and 2200.")
        ts = pd.Timestamp(d)
    except (ValueError, OverflowError, pd.errors.OutOfBoundsDatetime) as exc:
        raise APIError(422, "invalid_date_filter", f"Invalid or out-of-range {field_name}: '{raw}'. Use YYYY-MM-DD format.") from exc
    return ts


def _apply_eda_filters(
    df: pd.DataFrame,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    stores: str | None = None,
    categories: str | None = None,
    q: str | None = None,
) -> pd.DataFrame:
    out = df
    st_list = _parse_csv_list(stores)
    cat_list = _parse_csv_list(categories)
    if st_list:
        out = out[out["store_id"].isin(st_list)]
    if cat_list:
        out = out[out["category"].isin(cat_list)]
    if q and q.strip():
        ql = q.strip().lower()
        out = out[
            out["item_id"].astype(str).str.lower().str.contains(ql, regex=False)
            | out["store_id"].astype(str).str.lower().str.contains(ql, regex=False)
        ]
    dt_start = _parse_iso_calendar_date(start_date, "start_date") if start_date is not None and start_date.strip() else None
    dt_end = _parse_iso_calendar_date(end_date, "end_date") if end_date is not None and end_date.strip() else None
    if dt_start is not None and dt_end is not None and dt_start > dt_end:
        raise APIError(422, "invalid_date_range", "start_date must be on or before end_date.")
    if dt_start is not None:
        out = out[out["date"] >= dt_start]
    if dt_end is not None:
        out = out[out["date"] <= dt_end]
    return out


def _flush_zero_streak(buckets: dict[str, int], cur: int) -> None:
    if cur <= 0:
        return
    if cur <= 2:
        buckets["1-2d"] += 1
    elif cur <= 6:
        buckets["3-6d"] += 1
    elif cur <= 13:
        buckets["7-13d"] += 1
    elif cur <= 27:
        buckets["14-27d"] += 1
    else:
        buckets["28d+"] += 1


def _zero_streak_distribution(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Count consecutive calendar-day zero-sales streaks; breaks streak on missing calendar dates."""
    buckets = {"1-2d": 0, "3-6d": 0, "7-13d": 0, "14-27d": 0, "28d+": 0}
    for _, grp in df.sort_values(["store_id", "item_id", "date"]).groupby(["store_id", "item_id"], sort=False):
        qvals = grp["quantity"].to_numpy(dtype=np.float64)
        dvals = grp["date"].to_numpy(dtype="datetime64[D]")
        cur = 0
        prev_d = None
        for v, d in zip(qvals, dvals, strict=True):
            if prev_d is not None and int((d - prev_d).astype("timedelta64[D]").astype(np.int64)) > 1:
                _flush_zero_streak(buckets, cur)
                cur = 0
            if v == 0.0:
                cur += 1
            else:
                _flush_zero_streak(buckets, cur)
                cur = 0
            prev_d = d
        _flush_zero_streak(buckets, cur)
    return [{"bucket": k, "streak_count": int(v)} for k, v in buckets.items()]


SKU_KEYS = ["store_id", "item_id"]
CatalogKey = tuple[str, str, int, str]


def canonical_sku_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical row order for every persisted array and downstream SKU lookup."""
    if "region" not in df:
        df = df.assign(region="UNKNOWN")
    grouped = (
        df.sort_values([*SKU_KEYS, "date"], kind="stable")
        .assign(is_zero=lambda x: x.quantity.eq(0))
        .groupby(SKU_KEYS, as_index=False, sort=True)
        .agg(category=("category", "last"), region=("region", "last"),
             total_quantity=("quantity", "sum"), obs_count=("quantity", "count"),
             zero_days=("is_zero", "sum"), min_dt=("date", "min"), max_dt=("date", "max"),
             mean_qty=("quantity", "mean"), std_qty=("quantity", "std"))
    )
    grouped["series_idx"] = np.arange(len(grouped), dtype=np.int32)
    return grouped


def _rank_volume(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    # A transitive tie convention: discard floating summation noise beyond 14 significant digits.
    return df.assign(_volume=df.total_quantity.map(lambda x: float(format(x, ".14g")))).sort_values(
        ["_volume", *keys], ascending=[False, *([True] * len(keys))]
    ).drop(columns="_volume")


def resolve_sku_idx(
    meta_df: pd.DataFrame, store_id: str | None = None, item_id: str | None = None, *, ranked: bool = False,
) -> int:
    """Resolve complete, partial or omitted keys to the canonical panel index."""
    subset = meta_df
    for key, value in zip(SKU_KEYS, (store_id, item_id), strict=True):
        if value is not None:
            subset = subset[subset[key] == value]
    if subset.empty:
        raise APIError(404, "sku_not_found", f"Series ({store_id}, {item_id}) not found.")
    if not ranked:
        subset = _rank_volume(subset, SKU_KEYS)
    return int(subset["series_idx"].iloc[0])


def sku_digest(meta_df: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for pair in meta_df[SKU_KEYS].itertuples(index=False, name=None):
        digest.update(json.dumps(pair, separators=(",", ":")).encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class Catalog:
    ranked: pa.Table
    keys_sha256: str
    start: str
    end: str


@lru_cache(maxsize=4)
def _catalog_snapshot(key: CatalogKey, path: Path) -> Catalog:
    # Arrow buffers are immutable. Each caller receives its own pandas view.
    cols = [*SKU_KEYS, "category", "date", "quantity"]
    if "region" in pq.read_schema(path).names:
        cols.append("region")
    df = pd.read_parquet(path, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    meta = canonical_sku_aggregate(df)[[*SKU_KEYS, "series_idx", "category", "region", "total_quantity", "obs_count", "zero_days"]]
    return Catalog(
        pa.Table.from_pandas(_rank_volume(meta, SKU_KEYS), preserve_index=False),
        sku_digest(meta), df.date.min().date().isoformat(), df.date.max().date().isoformat(),
    )


def get_catalog(path: Path, key: CatalogKey | None = None) -> Catalog:
    return _catalog_snapshot(key or ("", "", 0, sha256_file(path)), path)


def compute_dataset_eda(
    parquet_path: Path,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    stores: str | None = None,
    categories: str | None = None,
    q: str | None = None,
) -> dict[str, Any]:
    """Compute filter-aware exploratory demand analytics with genuine equal-length preceding comparisons."""
    df_all = pd.read_parquet(parquet_path)
    df_all["date"] = pd.to_datetime(df_all["date"])
    if "region" not in df_all.columns:
        df_all["region"] = "UNKNOWN"
    df_all = df_all.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)

    available_filters = {
        "date_min": df_all["date"].min().date().isoformat() if len(df_all) else None,
        "date_max": df_all["date"].max().date().isoformat() if len(df_all) else None,
        "stores": sorted(df_all["store_id"].astype(str).unique().tolist()),
        "categories": sorted(df_all["category"].astype(str).unique().tolist()),
        "regions": sorted(df_all["region"].astype(str).unique().tolist()),
    }

    df = _apply_eda_filters(df_all, start_date=start_date, end_date=end_date, stores=stores, categories=categories, q=q)
    if len(df) == 0:
        return {
            "row_count": 0,
            "unique_series_count": 0,
            "stores": [],
            "categories": [],
            "regions": [],
            "total_quantity": 0.0,
            "mean_quantity": 0.0,
            "median_quantity": 0.0,
            "avg_daily_total_quantity": 0.0,
            "zero_sales_pct": 0.0,
            "data_coverage_pct": 0.0,
            "within_span_coverage_pct": 0.0,
            "requested_window_coverage_pct": 0.0,
            "requested_window_expected_cells": 0,
            "missing_calendar_dates_in_span": 0,
            "daily_total_series": [],
            "active_assortment_series": [],
            "weekly_seasonality": [],
            "monthly_seasonality": [],
            "category_breakdown": [],
            "store_breakdown": [],
            "top_series": [],
            "price_summary": {"available": False},
            "price_quantity_bins": [],
            "promo_summary": {"available": False},
            "holiday_summary": {"available": False},
            "intermittency_summary": {"median_adi": 0.0, "median_cv2": 0.0, "intermittent_series_share_pct": 0.0},
            "intermittency_matrix": [],
            "zero_streak_distribution": [],
            "previous_period_comparison": None,
            "available_filters": available_filters,
            "applied_filters": {"start_date": start_date, "end_date": end_date, "stores": stores, "categories": categories, "q": q},
            "data_scope": "custom_upload",
        }

    qty = df["quantity"].to_numpy(dtype=np.float64)
    daily = df.groupby("date", as_index=False).agg(total_quantity=("quantity", "sum"), active_series=("quantity", "count")).sort_values("date")
    daily_points = [
        {"date": d.date().isoformat(), "total_quantity": round(float(qt), 2)}
        for d, qt in zip(daily["date"], daily["total_quantity"], strict=True)
    ]
    active_assortment = [
        {"date": d.date().isoformat(), "active_series": int(cnt)}
        for d, cnt in zip(daily["date"], daily["active_series"], strict=True)
    ]

    dow_df = df.assign(dow=df["date"].dt.dayofweek).groupby("dow")["quantity"].mean()
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    weekly_seasonality = [
        {
            "day_of_week": dow_names[i],
            "mean_quantity": (round(float(dow_df[i]), 4) if i in dow_df.index else None),
        }
        for i in range(7)
    ]

    mon_df = df.assign(month=df["date"].dt.month).groupby("month")["quantity"].mean()
    mon_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_seasonality = [
        {"month": mon_names[m - 1], "month_num": int(m), "mean_quantity": round(float(mon_df.get(m, 0.0)), 4)}
        for m in sorted(mon_df.index.tolist())
    ]

    cat_df = _rank_volume(df.groupby("category", as_index=False)["quantity"].agg(total_quantity="sum", mean_quantity="mean", rows="count"), ["category"])
    category_breakdown = [
        {"category": str(r.category), "total_quantity": round(float(r.total_quantity), 2), "mean_quantity": round(float(r.mean_quantity), 4), "rows": int(r.rows)}
        for r in cat_df.itertuples(index=False)
    ]

    st_df = _rank_volume(df.groupby("store_id", as_index=False)["quantity"].agg(total_quantity="sum", mean_quantity="mean", rows="count"), ["store_id"])
    store_breakdown = [
        {"store_id": str(r.store_id), "total_quantity": round(float(r.total_quantity), 2), "mean_quantity": round(float(r.mean_quantity), 4), "rows": int(r.rows)}
        for r in st_df.itertuples(index=False)
    ]

    grp = _rank_volume(canonical_sku_aggregate(df), SKU_KEYS).rename(
        columns={"total_quantity": "total_qty", "obs_count": "obs_days"}
    )
    grp["std_qty"] = grp["std_qty"].fillna(0.0)
    grp["zero_pct"] = (grp["zero_days"] / grp["obs_days"].clip(lower=1) * 100.0).round(2)
    pos_days = (grp["obs_days"] - grp["zero_days"]).clip(lower=1)
    grp["adi"] = (grp["obs_days"] / pos_days).round(3)
    grp["cv2"] = ((grp["std_qty"] / grp["mean_qty"].replace(0.0, np.nan)) ** 2).fillna(0.0).round(3)

    expected_span_cells = int(sum((mx - mn).days + 1 for mn, mx in zip(grp["min_dt"], grp["max_dt"], strict=True)))
    missing_cal = max(expected_span_cells - int(len(df)), 0)
    coverage_pct = round(len(df) / expected_span_cells * 100.0, 2) if expected_span_cells > 0 else 100.0

    top_series = [
        {
            "store_id": str(r.store_id),
            "item_id": str(r.item_id),
            "category": str(r.category),
            "total_quantity": round(float(r.total_qty), 2),
            "mean_daily": round(float(r.mean_qty), 3),
            "zero_pct": float(r.zero_pct),
            "obs_days": int(r.obs_days),
        }
        for r in grp.head(15).itertuples(index=False)
    ]

    intermittency_matrix = [
        {
            "store_id": str(r.store_id),
            "item_id": str(r.item_id),
            "category": str(r.category),
            "adi": float(r.adi),
            "cv2": float(r.cv2),
            "zero_pct": float(r.zero_pct),
            "total_quantity": round(float(r.total_qty), 2),
        }
        for r in grp.head(250).itertuples(index=False)
    ]

    price_valid_df = df[df["price"].notna() & (df["price"] > 0)]
    if len(price_valid_df) > 0:
        pv = price_valid_df["price"]
        price_summary: dict[str, Any] = {
            "available": True,
            "min": round(float(pv.min()), 2),
            "median": round(float(pv.median()), 2),
            "max": round(float(pv.max()), 2),
            "mean": round(float(pv.mean()), 2),
        }
        try:
            bins = pd.qcut(pv, q=min(6, max(pv.nunique(), 1)), duplicates="drop")
            pbin = price_valid_df.assign(bin=bins).groupby("bin", observed=True)["quantity"].agg(["mean", "count"]).reset_index()
            price_quantity_bins = [
                {"price_band": str(r.bin), "mean_quantity": round(float(r.mean), 3), "observations": int(r.count)}
                for r in pbin.itertuples(index=False)
            ]
        except ValueError:
            price_quantity_bins = []
    else:
        price_summary = {"available": False}
        price_quantity_bins = []

    if int(df["promo"].sum()) > 0:
        pm = df.groupby("promo")["quantity"].mean()
        promo_summary: dict[str, Any] = {
            "available": True,
            "promo_row_share_pct": round(float((df["promo"] > 0).mean() * 100.0), 2),
            "mean_qty_non_promo": round(float(pm[0]), 4) if 0 in pm.index else None,
            "mean_qty_promo": round(float(pm[1]), 4) if 1 in pm.index else None,
            "observational_note": "Observational average only; not causal promotional lift.",
        }
    else:
        promo_summary = {"available": False}

    if int(df["holiday"].sum()) > 0:
        hl = df.groupby("holiday")["quantity"].mean()
        holiday_summary: dict[str, Any] = {
            "available": True,
            "holiday_row_share_pct": round(float((df["holiday"] > 0).mean() * 100.0), 2),
            "mean_qty_regular": round(float(hl[0]), 4) if 0 in hl.index else None,
            "mean_qty_holiday": round(float(hl[1]), 4) if 1 in hl.index else None,
            "observational_note": "Observational average only; not causal holiday effect.",
        }
    else:
        holiday_summary = {"available": False}

    # Valid equal-length preceding period comparison (ONLY when BOTH windows have full calendar coverage!)
    prev_cmp: dict[str, Any] | None = None
    cur_min = _parse_iso_calendar_date(start_date, "start_date") if start_date and start_date.strip() else df["date"].min()
    cur_max = _parse_iso_calendar_date(end_date, "end_date") if end_date and end_date.strip() else df["date"].max()
    try:
        cur_days = int((cur_max - cur_min).days + 1)
        prev_end = pd.Timestamp(cur_min.date() - _timedelta(days=1))
        prev_start = pd.Timestamp(prev_end.date() - _timedelta(days=cur_days - 1))
    except (OverflowError, ValueError, pd.errors.OutOfBoundsDatetime, pd.errors.OutOfBoundsTimedelta):
        cur_days = max(int((df["date"].max() - df["date"].min()).days + 1), 1)
        prev_end = None
        prev_start = None
    df_base = _apply_eda_filters(df_all, stores=stores, categories=categories, q=q)
    if prev_start is not None and prev_end is not None and cur_days >= 1 and len(df_base) > 0 and df_base["date"].min() <= prev_start:
        prev_slice = df_base[(df_base["date"] >= prev_start) & (df_base["date"] <= prev_end)]
        cur_cov_days = int(df["date"].nunique())
        prev_cov_days = int(prev_slice["date"].nunique())
        if cur_cov_days == cur_days and prev_cov_days == cur_days:
            prev_total = float(prev_slice["quantity"].sum())
            cur_total = float(np.sum(qty))
            prev_avg = float(prev_total / cur_days)
            cur_avg = float(cur_total / cur_days)
            current_counts = df.groupby(SKU_KEYS).size()
            previous_counts = prev_slice.groupby(SKU_KEYS).size()
            matched = current_counts.index.intersection(previous_counts.index)
            complete = int(((current_counts.loc[matched] == cur_days) & (previous_counts.loc[matched] == cur_days)).sum())
            union_count = len(current_counts.index.union(previous_counts.index))
            prev_cmp = {
                "current_sku_count": len(current_counts),
                "previous_sku_count": len(previous_counts),
                "matched_sku_count": len(matched),
                "matched_assortment_coverage_pct": round(100 * len(matched) / union_count, 2),
                "complete_matched_sku_count": complete,
                "like_for_like": complete == union_count,
                "comparison_scope": "all_observed_skus",
                "period_days": cur_days,
                "previous_start": prev_start.date().isoformat(),
                "previous_end": prev_end.date().isoformat(),
                "previous_total_quantity": round(prev_total, 2),
                "total_quantity_delta": round(cur_total - prev_total, 2),
                "total_quantity_delta_pct": round((cur_total - prev_total) / prev_total * 100.0, 2) if prev_total > 0 else None,
                "previous_avg_daily_quantity": round(prev_avg, 4),
                "avg_daily_delta_pct": round((cur_avg - prev_avg) / prev_avg * 100.0, 2) if prev_avg > 0 else None,
            }

    return {
        "row_count": int(len(df)),
        "unique_series_count": int(len(grp)),
        "stores": sorted(df["store_id"].astype(str).unique().tolist()),
        "categories": sorted(df["category"].astype(str).unique().tolist()),
        "regions": sorted(df["region"].astype(str).unique().tolist()),
        "total_quantity": round(float(np.sum(qty)), 2),
        "mean_quantity": round(float(np.mean(qty)), 4),
        "median_quantity": round(float(np.median(qty)), 4),
        "avg_daily_total_quantity": round(float(np.sum(qty) / max(cur_days, 1)), 2),
        "zero_sales_pct": round(float(np.mean(qty == 0.0) * 100.0), 2),
        "data_coverage_pct": coverage_pct,
        "within_span_coverage_pct": coverage_pct,
        "requested_window_expected_cells": cur_days * len(grp),
        "requested_window_coverage_pct": round(100 * len(df) / (cur_days * len(grp)), 2),
        "missing_calendar_dates_in_span": missing_cal,
        "daily_total_series": daily_points,
        "active_assortment_series": active_assortment,
        "weekly_seasonality": weekly_seasonality,
        "monthly_seasonality": monthly_seasonality,
        "category_breakdown": category_breakdown,
        "store_breakdown": store_breakdown,
        "top_series": top_series,
        "price_summary": price_summary,
        "price_quantity_bins": price_quantity_bins,
        "promo_summary": promo_summary,
        "holiday_summary": holiday_summary,
        "intermittency_summary": {
            "median_adi": round(float(grp["adi"].median()), 3),
            "median_cv2": round(float(grp["cv2"].median()), 3),
            "intermittent_series_share_pct": round(float((grp["zero_pct"] >= 30.0).mean() * 100.0), 2),
        },
        "intermittency_matrix": intermittency_matrix,
        "zero_streak_distribution": _zero_streak_distribution(df),
        "previous_period_comparison": prev_cmp,
        "available_filters": available_filters,
        "applied_filters": {"start_date": start_date, "end_date": end_date, "stores": stores, "categories": categories, "q": q},
        "data_scope": "custom_upload",
    }


def compute_quality_examples(
    parquet_path: Path,
    version_meta: dict[str, Any],
    compare_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return bounded sample rows explaining missing calendar dates, zero sales, price issues & version diffs."""
    df = pd.read_parquet(parquet_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)

    missing_gaps: list[dict[str, Any]] = []
    for (sid, iid), grp in df.groupby(["store_id", "item_id"], sort=False):
        dts = grp["date"].sort_values().tolist()
        for prev_d, cur_d in zip(dts, dts[1:], strict=False):
            gap = (cur_d - prev_d).days - 1
            if gap > 0:
                missing_gaps.append({
                    "store_id": str(sid),
                    "item_id": str(iid),
                    "previous_observed_date": prev_d.date().isoformat(),
                    "next_observed_date": cur_d.date().isoformat(),
                    "missing_days": int(gap),
                })
                if len(missing_gaps) >= 15:
                    break
        if len(missing_gaps) >= 15:
            break

    zero_sample = [
        {"date": r.date.date().isoformat(), "store_id": str(r.store_id), "item_id": str(r.item_id), "quantity": 0.0, "price": (None if pd.isna(r.price) else round(float(r.price), 2))}
        for r in df[df["quantity"] == 0.0].head(10).itertuples(index=False)
    ]
    price_null_sample = [
        {"date": r.date.date().isoformat(), "store_id": str(r.store_id), "item_id": str(r.item_id), "quantity": float(r.quantity), "price": None}
        for r in df[df["price"].isna()].head(10).itertuples(index=False)
    ]

    ver_diff: dict[str, Any] | None = None
    if compare_meta is not None:
        v_rep = version_meta.get("validation_report") or {}
        c_rep = compare_meta.get("validation_report") or {}
        ver_diff = {
            "version_a": compare_meta.get("version"),
            "version_b": version_meta.get("version"),
            "row_count_delta": int(version_meta.get("row_count", 0)) - int(compare_meta.get("row_count", 0)),
            "unique_series_delta": int(version_meta.get("unique_series_count", 0)) - int(compare_meta.get("unique_series_count", 0)),
            "missing_dates_delta": int(v_rep.get("missing_calendar_dates_in_span", 0)) - int(c_rep.get("missing_calendar_dates_in_span", 0)),
            "zero_sales_delta": int(v_rep.get("observed_zero_sales_rows", 0)) - int(c_rep.get("observed_zero_sales_rows", 0)),
            "date_min_changed": version_meta.get("date_min") != compare_meta.get("date_min"),
            "date_max_changed": version_meta.get("date_max") != compare_meta.get("date_max"),
            "mapping_changed": version_meta.get("column_mapping") != compare_meta.get("column_mapping"),
            "fingerprint_changed": version_meta.get("fingerprint_sha256") != compare_meta.get("fingerprint_sha256"),
        }

    return {
        "sample_missing_date_gaps": missing_gaps,
        "sample_zero_sales_rows": zero_sample,
        "sample_missing_price_rows": price_null_sample,
        "version_diff": ver_diff,
        "note": "Missing calendar dates are kept separate from observed zero sales (neither confirms stockouts).",
    }


def compute_sku_series(
    parquet_path: Path,
    bundles: list[ArtifactBundle],
    *,
    catalog: Catalog,
    include_extension: bool = False,
    store_id: str | None = None,
    item_id: str | None = None,
    history_days: int = 90,
    include_val_pred: bool = True,
    horizon_days: int = 14,
) -> dict[str, Any]:
    """Return date-aligned SKU history (gaps as null!) plus matching saved validation/future forecasts."""
    keys_df = catalog.ranked.to_pandas()
    s_idx = resolve_sku_idx(keys_df, store_id, item_id, ranked=True)
    row = keys_df[keys_df.series_idx == s_idx].iloc[0]
    sid, iid = str(row["store_id"]), str(row["item_id"])
    history = pd.read_parquet(
        parquet_path, columns=["date", "quantity"], filters=[("store_id", "==", sid), ("item_id", "==", iid)]
    )
    history.index = pd.to_datetime(history["date"])
    tail_dates = pd.date_range(catalog.start, catalog.end)[-history_days:]
    dates_out = tail_dates.strftime("%Y-%m-%d").tolist()
    actuals_out = [None if pd.isna(v) else round(float(v), 3) for v in history.quantity.reindex(tail_dates)]
    val_preds: dict[str, dict[str, Any]] = {}
    future_preds: dict[str, dict[str, Any]] = {}
    for bundle in bundles:
        name = bundle.row.model_name
        identity = bundle.identity
        if include_val_pred:
            val = bundle.validation[s_idx].tolist()
            val_preds[name] = {
                **identity,
                "origin_date": bundle.meta["validation_origin_date"],
                "eval_start_date": bundle.meta["validation_start_date"],
                "eval_end_date": bundle.meta["validation_end_date"],
                "values": ([None] * len(dates_out) + val)[-len(dates_out):],
            }
        direct = bundle.forecast[s_idx, :horizon_days]
        need = horizon_days - len(direct)
        dates = pd.date_range(catalog.end, periods=horizon_days + 1)[1:].strftime("%Y-%m-%d").tolist()
        extended = need if include_extension else 0
        entry = {
            **identity, "origin_date": catalog.end, "dates": dates[:len(direct)],
            "values": direct.tolist(), "requested_horizon_days": horizon_days,
            "directly_predicted_days": len(direct), "returned_days": len(direct) + extended,
            "truncated_days": need - extended, "extrapolated_days": extended,
        }
        if extended:
            period = min(7, len(direct))
            entry["extension"] = {
                "dates": dates[len(direct):], "values": np.resize(direct[-period:], need).tolist(),
                "method": f"periodic_{period}d_tail_repeat", "calibrated": False,
            }
        future_preds[name] = entry

    return {
        "sku_meta": {
            "store_id": sid,
            "item_id": iid,
            "category": str(row["category"]),
            "region": str(row["region"]),
            "obs_count": int(row["obs_count"]),
            "total_quantity": round(float(row["total_quantity"]), 2),
        },
        "dates": dates_out,
        "actual": actuals_out,
        "missing_dates_represented_as_null": True,
        "available_models": sorted(future_preds),
        "val_predictions": val_preds,
        "future_predictions": future_preds,
        "catalog_sample": [
            {"store_id": str(r.store_id), "item_id": str(r.item_id), "category": str(r.category)}
            for r in keys_df.head(100).itertuples(index=False)
        ],
    }


def list_dataset_skus(
    parquet_path: Path,
    *,
    catalog_key: CatalogKey | None = None,
    q: str | None = None,
    store: str | None = None,
    category: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Scalable server-side SKU catalog search, filter, and pagination (no silent 100-SKU cap!).

    Sorted deterministically by (-total_observed_volume, store_id ASC, item_id ASC).
    """
    grp = get_catalog(parquet_path, catalog_key).ranked.to_pandas()
    all_stores = sorted(grp["store_id"].astype(str).unique().tolist())
    all_cats = sorted(grp["category"].astype(str).unique().tolist())
    if store and store.strip():
        grp = grp[grp["store_id"] == store.strip()]
    if category and category.strip():
        grp = grp[grp["category"] == category.strip()]
    if q and q.strip():
        ql = q.strip().lower()
        grp = grp[
            grp["item_id"].astype(str).str.lower().str.contains(ql, regex=False)
            | grp["store_id"].astype(str).str.lower().str.contains(ql, regex=False)
        ]
    total = int(len(grp))
    page_df = grp.iloc[offset : offset + limit]
    items = [
        {
            "store_id": str(r.store_id),
            "item_id": str(r.item_id),
            "category": str(r.category),
            "region": str(r.region),
            "total_quantity": round(float(r.total_quantity), 2),
            "obs_count": int(r.obs_count),
            "zero_pct": round(float(r.zero_days / max(int(r.obs_count), 1) * 100.0), 2),
        }
        for r in page_df.itertuples(index=False)
    ]
    return {
        "total": total,
        "offset": int(offset),
        "limit": int(limit),
        "available_stores": all_stores,
        "available_categories": all_cats,
        "ordering_rule": "highest_observed_volume_tiebreak_store_item",
        "items": items,
    }


def export_filtered_dataset_csv(
    parquet_path: Path,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    stores: str | None = None,
    categories: str | None = None,
    q: str | None = None,
    max_rows: int = 50_000,
) -> tuple[str, int]:
    """Export filtered canonical dataset slice as formula-neutralized CSV (fail-closed above max_rows)."""
    df = pd.read_parquet(parquet_path)
    df["date"] = pd.to_datetime(df["date"])
    df = _apply_eda_filters(df, start_date=start_date, end_date=end_date, stores=stores, categories=categories, q=q)
    if len(df) > max_rows:
        raise APIError(
            413,
            "export_too_large",
            f"Filtered export contains {len(df)} rows (max {max_rows}). Narrow date, store, category, or SKU filters.",
        )
    df = df.sort_values(["store_id", "item_id", "date"]).copy()
    df["date"] = df["date"].dt.date.astype(str)
    buf = io.StringIO()
    cols = list(df.columns)
    writer = csv.writer(buf)
    writer.writerow(cols)
    for row in df.itertuples(index=False, name=None):
        writer.writerow([neutralize_csv_cell(None if pd.isna(v) else v) for v in row])
    return buf.getvalue(), int(len(df))


def build_custom_features(
    parquet_path: Path,
    out_features_path: Path,
    *,
    include_price_features: bool = True,
    include_calendar_features: bool = True,
    include_intermittency_features: bool = True,
) -> dict[str, Any]:
    """Build strictly causal per-(store_id, item_id) forecasting features (zero future leakage!).

    Every target-derived lag/rolling/intermittency feature shifts by >= 1 day inside each series.
    """
    df = pd.read_parquet(parquet_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)

    feature_cols: list[str] = []

    lookup_base = df[["store_id", "item_id", "date", "quantity"]].copy()
    for lag in (1, 7, 14, 28):
        cname = f"lag_{lag}"
        lk = lookup_base.copy()
        lk["date"] = lk["date"] + np.timedelta64(int(lag), "D")
        lk = lk.rename(columns={"quantity": cname})
        df = df.merge(lk, on=["store_id", "item_id", "date"], how="left")
        df[cname] = df[cname].astype(np.float32)
        feature_cols.append(cname)

    g = df.groupby(["store_id", "item_id"], sort=False)
    shifted = g["quantity"].shift(1)

    df["_s1"] = shifted
    sg = df.groupby(["store_id", "item_id"], sort=False)["_s1"]
    for win in (7, 28):
        rm = sg.transform(lambda s, w=win: s.rolling(w, min_periods=1).mean()).astype(np.float32)
        rs = sg.transform(lambda s, w=win: s.rolling(w, min_periods=2).std().fillna(0.0)).astype(np.float32)
        df[f"rmean_{win}"] = rm
        df[f"rstd_{win}"] = rs
        feature_cols.extend([f"rmean_{win}", f"rstd_{win}"])

    df["history_len"] = g.cumcount().astype(np.int32)
    feature_cols.append("history_len")

    if include_intermittency_features:
        df["_is_zero_s1"] = np.where(shifted.notna(), (shifted == 0.0).astype(np.float32), np.nan)
        df["zero_prop_hist"] = (
            df.groupby(["store_id", "item_id"], sort=False)["_is_zero_s1"]
            .transform(lambda s: s.expanding(min_periods=1).mean())
            .fillna(0.0)
            .astype(np.float32)
        )
        ds_list = np.zeros(len(df), dtype=np.float32)
        dates_ns = df["date"].to_numpy(dtype="datetime64[D]")
        q_vals_all = df["quantity"].to_numpy()
        for _, idxs in g.groups.items():
            last_pos_dt = None
            first_dt = dates_ns[idxs[0]]
            for idx_pos in idxs:
                cur_dt = dates_ns[idx_pos]
                if last_pos_dt is not None:
                    ds_list[idx_pos] = float((cur_dt - last_pos_dt).astype(int))
                else:
                    ds_list[idx_pos] = float((cur_dt - first_dt).astype(int) + 1)
                if q_vals_all[idx_pos] > 0.0:
                    last_pos_dt = cur_dt
        df["days_since_nonzero"] = ds_list
        feature_cols.extend(["zero_prop_hist", "days_since_nonzero"])
        df.drop(columns=["_is_zero_s1"], inplace=True)

    if include_calendar_features:
        df["dow"] = df["date"].dt.dayofweek.astype(np.int8)
        df["is_weekend"] = (df["dow"] >= 5).astype(np.int8)
        df["month"] = df["date"].dt.month.astype(np.int8)
        df["promo"] = df["promo"].astype(np.int8)
        df["holiday"] = df["holiday"].astype(np.int8)
        feature_cols.extend(["dow", "is_weekend", "month", "promo", "holiday"])

    if include_price_features:
        df["price_ffill"] = g["price"].ffill().astype(np.float32)
        df["_p_s1"] = g["price_ffill"].shift(1)
        p_mean = (
            df.groupby(["store_id", "item_id"], sort=False)["_p_s1"]
            .transform(lambda s: s.expanding(min_periods=1).mean())
            .astype(np.float32)
        )
        df["price_rel_hist"] = np.where(
            np.isfinite(df["price_ffill"]) & np.isfinite(p_mean) & (p_mean > 0.0),
            df["price_ffill"] / p_mean,
            1.0,
        ).astype(np.float32)
        feature_cols.extend(["price_ffill", "price_rel_hist"])
        df.drop(columns=["_p_s1"], inplace=True)

    df.drop(columns=["_s1"], inplace=True)

    out_features_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pq = out_features_path.with_suffix(f".{os.getpid()}.tmp.parquet")
    try:
        df.to_parquet(tmp_pq, index=False, compression="zstd")
        os.replace(tmp_pq, out_features_path)
    finally:
        if tmp_pq.exists():
            try:
                tmp_pq.unlink()
            except OSError:
                pass

    max_hist = g["history_len"].max()
    return {
        "feature_table_rows": int(len(df)),
        "feature_columns": feature_cols,
        "eligible_lag28_rows": int((df["history_len"] >= 28).sum()),
        "eligible_lag56_rows": int((df["history_len"] >= 56).sum()),
        "short_history_series_count": int(((max_hist >= 7) & (max_hist < 56)).sum()),
        "cold_start_series_count": int((max_hist < 7).sum()),
        "artifact_sha256": sha256_file(out_features_path),
        "leakage_note": (
            "All target-derived lag, rolling, and intermittency features shift strictly by >= 1 row inside each "
            "(store_id, item_id) series. Price rolling means use strictly historical rows."
        ),
    }
