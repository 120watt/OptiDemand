"""Phase 7C: EDA summaries and strictly causal feature engineering for custom datasets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from optidemand.api.services.storage import sha256_file


def compute_dataset_eda(parquet_path: Path) -> dict[str, Any]:
    """Compute exploratory demand analytics for any ingested canonical custom Parquet."""
    df = pd.read_parquet(parquet_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["store_id", "item_id", "date"])

    qty = df["quantity"].to_numpy(dtype=np.float64)
    daily = (
        df.groupby("date", as_index=False)["quantity"]
        .sum()
        .sort_values("date")
    )
    daily_points = [
        {"date": d.date().isoformat(), "total_quantity": round(float(q), 2)}
        for d, q in zip(daily["date"], daily["quantity"], strict=True)
    ]

    # Weekly seasonality (Mon=0 .. Sun=6)
    dow_df = df.assign(dow=df["date"].dt.dayofweek).groupby("dow")["quantity"].mean()
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    weekly_seasonality = [
        {"day_of_week": dow_names[i], "mean_quantity": round(float(dow_df.get(i, 0.0)), 4)}
        for i in range(7)
    ]

    # Per-series intermittency & top sellers
    grp = df.groupby(["store_id", "item_id", "category"], as_index=False).agg(
        total_qty=("quantity", "sum"),
        mean_qty=("quantity", "mean"),
        std_qty=("quantity", "std"),
        obs_days=("quantity", "count"),
        zero_days=("quantity", lambda s: int((s == 0.0).sum())),
    )
    grp["std_qty"] = grp["std_qty"].fillna(0.0)
    grp["zero_pct"] = (grp["zero_days"] / grp["obs_days"].clip(lower=1) * 100.0).round(2)
    pos_days = (grp["obs_days"] - grp["zero_days"]).clip(lower=1)
    grp["adi"] = (grp["obs_days"] / pos_days).round(3)
    grp["cv2"] = ((grp["std_qty"] / grp["mean_qty"].replace(0.0, np.nan)) ** 2).fillna(0.0).round(3)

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
        for r in grp.sort_values("total_qty", ascending=False).head(10).itertuples(index=False)
    ]

    price_valid = df["price"].dropna()
    price_summary = (
        {
            "available": True,
            "min": round(float(price_valid.min()), 2),
            "median": round(float(price_valid.median()), 2),
            "max": round(float(price_valid.max()), 2),
            "mean": round(float(price_valid.mean()), 2),
        }
        if len(price_valid) > 0
        else {"available": False}
    )

    promo_summary = None
    if int(df["promo"].sum()) > 0:
        pm = df.groupby("promo")["quantity"].mean()
        promo_summary = {
            "available": True,
            "promo_row_share_pct": round(float((df["promo"] > 0).mean() * 100.0), 2),
            "mean_qty_non_promo": round(float(pm.get(0, 0.0)), 4),
            "mean_qty_promo": round(float(pm.get(1, 0.0)), 4),
        }
    else:
        promo_summary = {"available": False}

    return {
        "row_count": int(len(df)),
        "unique_series_count": int(len(grp)),
        "stores": sorted(df["store_id"].unique().tolist()),
        "categories": sorted(df["category"].unique().tolist()),
        "regions": sorted(df["region"].unique().tolist()) if "region" in df.columns else ["UNKNOWN"],
        "total_quantity": round(float(np.sum(qty)), 2),
        "mean_quantity": round(float(np.mean(qty)), 4),
        "median_quantity": round(float(np.median(qty)), 4),
        "zero_sales_pct": round(float(np.mean(qty == 0.0) * 100.0), 2),
        "daily_total_series": daily_points,
        "weekly_seasonality": weekly_seasonality,
        "top_series": top_series,
        "price_summary": price_summary,
        "promo_summary": promo_summary,
        "intermittency_summary": {
            "median_adi": round(float(grp["adi"].median()), 3),
            "median_cv2": round(float(grp["cv2"].median()), 3),
            "intermittent_series_share_pct": round(float((grp["zero_pct"] >= 30.0).mean() * 100.0), 2),
        },
        "data_scope": "custom_upload",
    }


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

    g = df.groupby(["store_id", "item_id"], sort=False)
    feature_cols: list[str] = []

    # Core calendar-aware demand lags (merge on exact date - lag days, never shifting over gaps! — Review 016 M8)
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

    # Strictly shifted rolling stats inside each series (never include current row target!)
    df["_s1"] = shifted
    sg = df.groupby(["store_id", "item_id"], sort=False)["_s1"]
    for win in (7, 28):
        rm = sg.transform(lambda s, w=win: s.rolling(w, min_periods=1).mean()).astype(np.float32)
        rs = sg.transform(lambda s, w=win: s.rolling(w, min_periods=2).std().fillna(0.0)).astype(np.float32)
        df[f"rmean_{win}"] = rm
        df[f"rstd_{win}"] = rs
        feature_cols.extend([f"rmean_{win}", f"rstd_{win}"])

    # Causal history length strictly BEFORE current day
    df["history_len"] = g.cumcount().astype(np.int32)
    feature_cols.append("history_len")

    if include_intermittency_features:
        # Unbiased causal zero-sales proportion (row 0 NaN excluded from denominator! — Review 016 L2)
        df["_is_zero_s1"] = np.where(shifted.notna(), (shifted == 0.0).astype(np.float32), np.nan)
        df["zero_prop_hist"] = (
            df.groupby(["store_id", "item_id"], sort=False)["_is_zero_s1"]
            .transform(lambda s: s.expanding(min_periods=1).mean())
            .fillna(0.0)
            .astype(np.float32)
        )
        # True elapsed calendar days since last positive observation strictly before current date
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
