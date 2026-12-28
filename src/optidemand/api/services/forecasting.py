"""Phase 7C: Reusable forecasting, backtesting, and interval calibration for custom datasets.

Strictly reuses existing baseline & metric engines (`baselines.py`, `hurdle.py`, `metrics.py`).
LightGBM models persist as native `.lgb.txt` text boosters — NEVER pickle!
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from optidemand.api.errors import APIError
from optidemand.api.schemas.forecasting import SUPPORTED_MODELS
from optidemand.api.services.storage import sha256_file
from optidemand.evaluation.metrics import (
    compute_point_metrics,
    interval_coverage,
    interval_score,
    interval_width,
    pinball_loss,
)
from optidemand.forecasting.baselines import (
    croston_family,
    last_value_naive,
    moving_average,
    seasonal_naive_7,
    tsb_intermittent,
)
from optidemand.forecasting.hurdle import seasonal_tsb_7

MAX_PANEL_CELLS = 5_000_000


@dataclass(frozen=True)
class CustomPanel:
    meta_df: pd.DataFrame
    dates: list[str]
    sales_wide: np.ndarray   # (N, T) float64, 0 where inactive
    active_wide: np.ndarray  # (N, T) bool (False on missing calendar dates!)
    price_wide: np.ndarray   # (N, T) float64, NaN where missing
    group_codes: np.ndarray  # (N,) int codes for store|category


def load_custom_panel(parquet_path: Path, default_price: float = 10.0) -> CustomPanel:
    """Build dense chronological panel while keeping missing calendar dates masked False."""
    df = pd.read_parquet(parquet_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)

    meta_df = (
        df.groupby(["store_id", "item_id"], as_index=False)
        .agg(category=("category", "first"), obs_count=("quantity", "count"))
        .sort_values(["store_id", "item_id"])
        .reset_index(drop=True)
    )
    meta_df["series_idx"] = np.arange(len(meta_df), dtype=np.int32)
    key_map = {(r.store_id, r.item_id): int(r.series_idx) for r in meta_df.itertuples(index=False)}

    d_min = df["date"].min()
    d_max = df["date"].max()
    full_dates = pd.date_range(d_min, d_max, freq="D")
    date_strs = [d.date().isoformat() for d in full_dates]
    date_map = {d: i for i, d in enumerate(full_dates)}

    n_skus = len(meta_df)
    t_len = len(full_dates)
    if n_skus * t_len > MAX_PANEL_CELLS:
        raise APIError(
            413,
            "panel_too_large",
            f"Dense SKU x calendar-day panel ({n_skus} x {t_len} = {n_skus * t_len:,} cells) exceeds {MAX_PANEL_CELLS:,} limit.",
        )
    sales = np.zeros((n_skus, t_len), dtype=np.float64)
    active = np.zeros((n_skus, t_len), dtype=bool)
    prices = np.full((n_skus, t_len), np.nan, dtype=np.float64)

    s_idx = [key_map[(s, i)] for s, i in zip(df["store_id"], df["item_id"], strict=True)]
    t_idx = [date_map[d] for d in df["date"]]
    sales[s_idx, t_idx] = np.maximum(df["quantity"].to_numpy(dtype=np.float64), 0.0)
    active[s_idx, t_idx] = True
    p_vals = df["price"].to_numpy(dtype=np.float64)
    prices[s_idx, t_idx] = p_vals

    # Last observed price per SKU (fallback strictly to positive default_price)
    fallback_p = float(np.nanmedian(prices)) if np.any(np.isfinite(prices) & (prices > 0.0)) else default_price
    if not np.isfinite(fallback_p) or fallback_p <= 0.0:
        fallback_p = default_price
    origin_prices = np.empty(n_skus, dtype=np.float64)
    for k in range(n_skus):
        fin = np.flatnonzero(np.isfinite(prices[k]) & (prices[k] > 0.0))
        origin_prices[k] = float(prices[k, fin[-1]]) if fin.size > 0 else fallback_p
    meta_df["origin_price"] = origin_prices

    grp_codes = (
        meta_df[["store_id", "category"]]
        .astype(str)
        .agg("|".join, axis=1)
        .astype("category")
        .cat.codes.to_numpy(dtype=np.int32)
    )
    return CustomPanel(
        meta_df=meta_df,
        dates=date_strs,
        sales_wide=sales,
        active_wide=active,
        price_wide=prices,
        group_codes=grp_codes,
    )


def _masked_active_last(sales_hist: np.ndarray, active_hist: np.ndarray) -> np.ndarray:
    """Return last genuinely observed sales value per SKU (ignores missing-date gaps)."""
    n_skus = sales_hist.shape[0]
    out = np.zeros(n_skus, dtype=np.float64)
    for i in range(n_skus):
        idx = np.flatnonzero(active_hist[i])
        if idx.size > 0:
            out[i] = max(float(sales_hist[i, idx[-1]]), 0.0)
    return out


def _masked_active_weekday_tail(sales_hist: np.ndarray, active_hist: np.ndarray, horizon: int) -> np.ndarray:
    """Weekday-aligned seasonal naive strictly from observed active days (no gap->zero leakage)."""
    n_skus, t_len = sales_hist.shape
    fallback = _masked_active_last(sales_hist, active_hist)
    out = np.zeros((n_skus, horizon), dtype=np.float64)
    for i in range(n_skus):
        for h in range(horizon):
            tgt_mod = (t_len + h) % 7
            # Walk backwards for most recent matching weekday where active is True
            found = False
            for t_idx in range(t_len - 1, -1, -1):
                if (t_idx % 7) == tgt_mod and active_hist[i, t_idx]:
                    out[i, h] = max(float(sales_hist[i, t_idx]), 0.0)
                    found = True
                    break
            if not found:
                out[i, h] = fallback[i]
    return out


def _predict_baseline_model(
    model_name: str,
    panel: CustomPanel,
    origin_t: int,
    horizon: int,
) -> np.ndarray:
    sh = panel.sales_wide[:, :origin_t]
    ah = panel.active_wide[:, :origin_t]
    if model_name == "last_value_naive":
        if np.all(ah[:, -1]):
            return np.maximum(last_value_naive(sh, horizon=horizon), 0.0).astype(np.float64)
        return np.repeat(_masked_active_last(sh, ah)[:, None], horizon, axis=1)
    if model_name == "seasonal_naive_7":
        if sh.shape[1] >= 7 and np.all(ah[:, -7:]):
            return np.maximum(seasonal_naive_7(sh, horizon=horizon), 0.0).astype(np.float64)
        return _masked_active_weekday_tail(sh, ah, horizon=horizon)
    if model_name == "moving_average_28":
        return np.maximum(moving_average(sh, ah, window=28, horizon=horizon), 0.0).astype(np.float64)
    if model_name == "croston_sba":
        return np.maximum(croston_family(sh, ah, variant="sba", horizon=horizon), 0.0).astype(np.float64)
    if model_name == "tsb_intermittent":
        return np.maximum(tsb_intermittent(sh, ah, horizon=horizon), 0.0).astype(np.float64)
    if model_name == "seasonal_tsb_7":
        return np.maximum(seasonal_tsb_7(sh, ah, panel.group_codes, horizon=horizon), 0.0).astype(np.float64)
    raise ValueError(f"Unsupported baseline model: {model_name}")


def _build_direct_lgbm_matrix(
    panel: CustomPanel,
    t_start: int,
    t_end: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal direct feature matrix using only history <= origin_t to predict t + h."""
    n_skus = panel.sales_wide.shape[0]
    dates_dt = pd.to_datetime(panel.dates)
    rows_x: list[np.ndarray] = []
    rows_y: list[float] = []

    for origin_t in range(max(t_start, 7), t_end):
        sh = panel.sales_wide[:, :origin_t]
        ah = panel.active_wide[:, :origin_t]
        lag1 = sh[:, -1]
        lag7 = sh[:, -7] if origin_t >= 7 else lag1
        lag14 = sh[:, -14] if origin_t >= 14 else lag7
        w7_cnt = np.maximum(np.sum(ah[:, -7:], axis=1), 1.0)
        rmean7 = np.sum(np.where(ah[:, -7:], sh[:, -7:], 0.0), axis=1) / w7_cnt
        w28 = min(28, origin_t)
        w28_s = np.where(ah[:, -w28:], sh[:, -w28:], np.nan)
        w28_cnt = np.maximum(np.sum(ah[:, -w28:], axis=1), 1.0)
        rmean28 = np.sum(np.where(ah[:, -w28:], sh[:, -w28:], 0.0), axis=1) / w28_cnt
        with np.errstate(all="ignore"):
            rstd28 = np.nan_to_num(np.nanstd(w28_s, axis=1), nan=0.0)
        zero_p = 1.0 - (np.sum(np.where(ah[:, -w28:], (sh[:, -w28:] > 0).astype(np.float64), 0.0), axis=1) / w28_cnt)

        for h in range(1, horizon + 1):
            tgt_t = origin_t + h - 1
            if tgt_t >= t_end:
                break
            tgt_active = panel.active_wide[:, tgt_t]
            if not np.any(tgt_active):
                continue
            dt = dates_dt[tgt_t]
            dow = float(dt.dayofweek)
            is_wknd = 1.0 if dt.dayofweek >= 5 else 0.0
            h_f = float(h)
            for s in np.flatnonzero(tgt_active):
                rows_x.append(np.array([
                    lag1[s], lag7[s], lag14[s], rmean7[s], rmean28[s], rstd28[s],
                    zero_p[s], dow, is_wknd, h_f, float(panel.group_codes[s]),
                ], dtype=np.float32))
                rows_y.append(float(panel.sales_wide[s, tgt_t]))

    _ = n_skus
    if not rows_x:
        return np.empty((0, 11), dtype=np.float32), np.empty((0,), dtype=np.float32)
    return np.vstack(rows_x), np.asarray(rows_y, dtype=np.float32)


def _predict_lgbm_origin(
    booster: lgb.Booster,
    panel: CustomPanel,
    origin_t: int,
    horizon: int,
) -> np.ndarray:
    """Direct multi-step predictions from origin_t strictly using history < origin_t."""
    n_skus = panel.sales_wide.shape[0]
    dates_dt = pd.to_datetime(panel.dates)
    sh = panel.sales_wide[:, :origin_t]
    ah = panel.active_wide[:, :origin_t]
    lag1 = sh[:, -1]
    lag7 = sh[:, -7] if origin_t >= 7 else lag1
    lag14 = sh[:, -14] if origin_t >= 14 else lag7
    w7_cnt = np.maximum(np.sum(ah[:, -7:], axis=1), 1.0)
    rmean7 = np.sum(np.where(ah[:, -7:], sh[:, -7:], 0.0), axis=1) / w7_cnt
    w28 = min(28, origin_t)
    w28_s = np.where(ah[:, -w28:], sh[:, -w28:], np.nan)
    w28_cnt = np.maximum(np.sum(ah[:, -w28:], axis=1), 1.0)
    rmean28 = np.sum(np.where(ah[:, -w28:], sh[:, -w28:], 0.0), axis=1) / w28_cnt
    with np.errstate(all="ignore"):
        rstd28 = np.nan_to_num(np.nanstd(w28_s, axis=1), nan=0.0)
    zero_p = 1.0 - (np.sum(np.where(ah[:, -w28:], (sh[:, -w28:] > 0).astype(np.float64), 0.0), axis=1) / w28_cnt)

    last_dt = dates_dt[-1]
    out = np.zeros((n_skus, horizon), dtype=np.float64)
    for h in range(1, horizon + 1):
        tgt_t = origin_t + h - 1
        dt = (
            dates_dt[tgt_t]
            if tgt_t < len(dates_dt)
            else last_dt + timedelta(days=int(tgt_t - len(dates_dt) + 1))
        )
        x_h = np.column_stack([
            lag1, lag7, lag14, rmean7, rmean28, rstd28, zero_p,
            np.full(n_skus, float(dt.dayofweek)),
            np.full(n_skus, 1.0 if dt.dayofweek >= 5 else 0.0),
            np.full(n_skus, float(h)),
            panel.group_codes.astype(np.float64),
        ]).astype(np.float32)
        out[:, h - 1] = np.maximum(booster.predict(x_h), 0.0)
    return out


LGBM_CUSTOM_FEATURES = [
    "lag_1", "lag_7", "lag_14", "rmean_7", "rmean_28", "rstd_28",
    "zero_prop_28", "dow", "is_weekend", "horizon_step", "group_code",
]


def _save_npy_atomic(path: Path, arr: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)
    return sha256_file(path)


def train_and_evaluate_custom_models(
    parquet_path: Path,
    models_dir: Path,
    *,
    requested_models: list[str],
    horizon_days: int = 14,
    validation_days: int = 14,
    seed: int = 42,
    num_boost_round: int = 80,
) -> dict[str, Any]:
    """Train supported baselines + optional LightGBM Tweedie on custom data (chronological split!)."""
    panel = load_custom_panel(parquet_path)
    n_skus, t_len = panel.sales_wide.shape
    val_days = min(int(validation_days), max(t_len // 3, 1))
    origin_t = t_len - val_days
    if origin_t < 1:
        raise ValueError("Dataset must contain at least 2 distinct calendar days for chronological evaluation.")

    y_val = panel.sales_wide[:, origin_t:t_len]
    m_val = panel.active_wide[:, origin_t:t_len]
    eval_h = min(int(horizon_days), val_days)
    y_eval = y_val[:, :eval_h]
    m_eval = m_val[:, :eval_h]

    model_results: list[dict[str, Any]] = []
    forecasts_saved: dict[str, str] = {}
    artifacts_to_register: list[dict[str, Any]] = []

    for mname in requested_models:
        if mname == "lgbm_tweedie":
            if origin_t < 28:
                model_results.append({
                    "model_name": mname,
                    "status": "skipped_insufficient_history",
                    "reason": f"LightGBM requires >= 28 training days; dataset has {origin_t} pre-validation days.",
                    "metrics": None,
                })
                continue
            x_tr, y_tr = _build_direct_lgbm_matrix(panel, t_start=14, t_end=origin_t, horizon=eval_h)
            if len(y_tr) < 20:
                model_results.append({
                    "model_name": mname,
                    "status": "skipped_insufficient_rows",
                    "reason": f"LightGBM requires >= 20 training examples; got {len(y_tr)}.",
                    "metrics": None,
                })
                continue
            ds = lgb.Dataset(x_tr, label=y_tr, feature_name=LGBM_CUSTOM_FEATURES, free_raw_data=True)
            params: dict[str, Any] = {
                "objective": "tweedie",
                "tweedie_variance_power": 1.2,
                "learning_rate": 0.05,
                "num_leaves": 15,
                "min_data_in_leaf": max(5, min(20, len(y_tr) // 10)),
                "verbosity": -1,
                "seed": seed,
                "num_threads": 2,
            }
            bst = lgb.train(params, ds, num_boost_round=num_boost_round)
            val_pred = _predict_lgbm_origin(bst, panel, origin_t=origin_t, horizon=eval_h)
            # Refit on full history strictly for future horizon forecasts (separate artifact!)
            x_full, y_full = _build_direct_lgbm_matrix(panel, t_start=14, t_end=t_len, horizon=horizon_days)
            ds_full = lgb.Dataset(x_full, label=y_full, feature_name=LGBM_CUSTOM_FEATURES, free_raw_data=True)
            bst_full = lgb.train(params, ds_full, num_boost_round=num_boost_round)
            fut_pred = _predict_lgbm_origin(bst_full, panel, origin_t=t_len, horizon=horizon_days)

            booster_path = models_dir / f"{mname}.lgb.txt"
            models_dir.mkdir(parents=True, exist_ok=True)
            bst_full.save_model(str(booster_path))
            b_sha = sha256_file(booster_path)
            train_rows = int(len(y_full))
            art_fmt = "lgb_txt"
            art_path = booster_path
        else:
            val_pred = _predict_baseline_model(mname, panel, origin_t=origin_t, horizon=eval_h)
            fut_pred = _predict_baseline_model(mname, panel, origin_t=t_len, horizon=horizon_days)
            param_path = models_dir / f"{mname}_meta.json"
            models_dir.mkdir(parents=True, exist_ok=True)
            import json
            param_path.write_text(
                json.dumps({"model_name": mname, "horizon_days": horizon_days, "origin_days": t_len}, indent=2),
                encoding="utf-8",
            )
            b_sha = sha256_file(param_path)
            train_rows = int(np.sum(panel.active_wide[:, :origin_t]))
            art_fmt = "json_params"
            art_path = param_path

        # Evaluate strictly on observed (non-missing-calendar-date!) validation cells
        yt_flat = y_eval[m_eval]
        yp_flat = val_pred[m_eval]
        pts = compute_point_metrics(yt_flat, yp_flat)

        # Residual-based prediction intervals (empirical quantiles of signed validation residuals)
        resid = yt_flat - yp_flat
        q10 = float(np.quantile(resid, 0.10))
        q50 = float(np.quantile(resid, 0.50))
        q90 = float(np.quantile(resid, 0.90))
        q95 = float(np.quantile(resid, 0.95))
        lo_v = np.maximum(yp_flat + q10, 0.0)
        hi_v = np.maximum(yp_flat + q90, lo_v)
        mid_v = np.clip(yp_flat + q50, lo_v, hi_v)
        p95_v = np.maximum(yp_flat + q95, hi_v)

        calibration = {
            "residual_quantiles": {"q10": round(q10, 4), "q50": round(q50, 4), "q90": round(q90, 4), "q95": round(q95, 4)},
            "p10_p90_coverage": round(interval_coverage(yt_flat, lo_v, hi_v), 4),
            "p10_p90_width": round(interval_width(lo_v, hi_v), 4),
            "winkler_score_80": round(interval_score(yt_flat, lo_v, hi_v, alpha=0.20), 4),
            "pinball_p10": round(pinball_loss(yt_flat, lo_v, 0.10), 4),
            "pinball_p50": round(pinball_loss(yt_flat, mid_v, 0.50), 4),
            "pinball_p90": round(pinball_loss(yt_flat, hi_v, 0.90), 4),
            "pinball_p95": round(pinball_loss(yt_flat, p95_v, 0.95), 4),
            "note": "In-sample empirical residual quantiles from chronological validation window (diagnostic, not out-of-sample conformal).",
        }

        import json as _json

        fut_path = models_dir / f"forecast_{mname}.npy"
        _save_npy_atomic(fut_path, fut_pred.astype(np.float32))
        val_path = models_dir / f"val_pred_{mname}.npy"
        _save_npy_atomic(val_path, val_pred.astype(np.float32))
        # Persist exact date alignment metadata so historical simulation never uses mismatched fortnights (Review 017 H)
        (models_dir / f"val_pred_{mname}_meta.json").write_text(
            _json.dumps(
                {
                    "model_name": mname,
                    "n_skus": int(n_skus),
                    "origin_date": panel.dates[origin_t - 1],
                    "eval_start_date": panel.dates[origin_t],
                    "eval_end_date": panel.dates[origin_t + eval_h - 1],
                    "eval_days": int(eval_h),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        forecasts_saved[mname] = fut_path.name

        metrics_full = {**pts, "calibration": calibration, "horizon_evaluated_days": eval_h}
        model_results.append({
            "model_name": mname,
            "status": "trained",
            "artifact_format": art_fmt,
            "artifact_sha256": b_sha,
            "train_rows": train_rows,
            "metrics": metrics_full,
        })
        artifacts_to_register.append({
            "model_name": mname,
            "artifact_format": art_fmt,
            "artifact_path": art_path,
            "artifact_sha256": b_sha,
            "metrics": metrics_full,
            "feature_cols": LGBM_CUSTOM_FEATURES if mname == "lgbm_tweedie" else ["history_quantity"],
            "train_rows": train_rows,
        })

    # Rank trained models honestly by RMSE
    trained = [r for r in model_results if r["status"] == "trained" and r["metrics"] is not None]
    ranked = sorted(trained, key=lambda r: r["metrics"]["rmse"])
    best_model = ranked[0]["model_name"] if ranked else None

    return {
        "dataset_scope": "custom_upload",
        "n_skus": n_skus,
        "total_calendar_days": t_len,
        "train_origin_day_index": origin_t,
        "validation_days": eval_h,
        "horizon_days": horizon_days,
        "best_model_by_rmse": best_model,
        "model_results": model_results,
        "artifacts": artifacts_to_register,
        "forecasts_saved": forecasts_saved,
    }


def run_custom_backtest(
    parquet_path: Path,
    *,
    models: list[str],
    horizon_days: int = 14,
    n_folds: int = 2,
) -> dict[str, Any]:
    """Chronological rolling-origin backtest for baseline models on custom uploaded data."""
    panel = load_custom_panel(parquet_path)
    _, t_len = panel.sales_wide.shape
    folds_out: list[dict[str, Any]] = []
    eff_h = min(int(horizon_days), max(t_len // (n_folds + 1), 1))

    for f_i in range(n_folds):
        origin_t = t_len - (n_folds - f_i) * eff_h
        if origin_t < 7:
            continue
        yt = panel.sales_wide[:, origin_t : origin_t + eff_h]
        mt = panel.active_wide[:, origin_t : origin_t + eff_h]
        fold_metrics: dict[str, Any] = {}
        for mname in models:
            if mname == "lgbm_tweedie":
                fold_metrics[mname] = {"status": "use_train_endpoint_for_lgbm"}
                continue
            yp = _predict_baseline_model(mname, panel, origin_t=origin_t, horizon=eff_h)
            fold_metrics[mname] = compute_point_metrics(yt[mt], yp[mt])
        folds_out.append({
            "fold": f_i + 1,
            "origin_date": panel.dates[origin_t - 1],
            "eval_start": panel.dates[origin_t],
            "eval_end": panel.dates[origin_t + eff_h - 1],
            "metrics": fold_metrics,
        })

    return {
        "dataset_scope": "custom_upload",
        "horizon_days": eff_h,
        "folds_evaluated": len(folds_out),
        "folds": folds_out,
    }


def load_or_fallback_forecast(
    panel: CustomPanel,
    models_dir: Path,
    requested_model: str | None,
    horizon_days: int,
) -> tuple[np.ndarray, str, bool]:
    """Load allowlisted saved custom forecast (no pickle!) or causal seasonal_naive_7 fallback."""
    if requested_model is not None and requested_model not in SUPPORTED_MODELS:
        raise APIError(400, "unsupported_model", f"Unsupported model '{requested_model}'. Allowed: {list(SUPPORTED_MODELS)}.")
    candidates = [requested_model] if requested_model else ["lgbm_tweedie", "seasonal_tsb_7", "seasonal_naive_7"]
    mdir_res = models_dir.resolve()
    for m in candidates:
        if not m or m not in SUPPORTED_MODELS:
            continue
        fp = (models_dir / f"forecast_{m}.npy").resolve()
        try:
            fp.relative_to(mdir_res)
        except ValueError as exc:
            raise APIError(400, "invalid_path", "Unsafe model artifact path.") from exc
        if fp.exists():
            arr = np.load(fp, allow_pickle=False).astype(np.float64)
            if arr.shape[0] == len(panel.meta_df) and arr.shape[1] > 0:
                if arr.shape[1] >= horizon_days:
                    return np.maximum(arr[:, :horizon_days], 0.0), m, False
                # Preserve existing first days and extend ONLY the missing tail (Review 016 H9!)
                tail = arr[:, -min(7, arr.shape[1]) :]
                need = horizon_days - arr.shape[1]
                reps = int(np.ceil(need / tail.shape[1]))
                ext = np.tile(tail, (1, reps))[:, :need]
                return np.maximum(np.concatenate([arr, ext], axis=1), 0.0), m, False
    # Honest causal fallback when no trained forecast artifact exists yet
    fb = _predict_baseline_model("seasonal_naive_7", panel, origin_t=panel.sales_wide.shape[1], horizon=horizon_days)
    return fb, "seasonal_naive_7", True
