"""Phase 7C: Reusable forecasting, backtesting, and interval calibration for custom datasets.

Strictly reuses existing baseline & metric engines (`baselines.py`, `hurdle.py`, `metrics.py`).
Production XGBoost models persist as native `.xgb.json` boosters (and optional research LightGBM
models as `.lgb.txt` text boosters) — NEVER pickle!
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from optidemand.api.db.models import DatasetVersion, ModelArtifact
from optidemand.api.errors import APIError
from optidemand.api.repositories.experiments import ExperimentRepository
from optidemand.api.schemas.forecasting import SUPPORTED_MODELS
from optidemand.api.services.analytics import (
    Catalog,
    canonical_sku_aggregate,
    get_catalog,
    resolve_sku_idx,
    sku_digest,
)
from optidemand.api.services.storage import IsolatedStorage, sha256_file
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

MAX_PANEL_CELLS = 12_000_000


@dataclass(frozen=True)
class CustomPanel:
    meta_df: pd.DataFrame
    dates: list[str]
    sales_wide: np.ndarray  # (N, T) float64, 0 where inactive
    active_wide: np.ndarray  # (N, T) bool (False on missing calendar dates!)
    price_wide: np.ndarray  # (N, T) float64, NaN where missing
    group_codes: np.ndarray  # (N,) int codes for (store, category)


def load_custom_panel(parquet_path: Path, default_price: float = 10.0) -> CustomPanel:
    """Build dense chronological panel while keeping missing calendar dates masked False."""
    df = pd.read_parquet(parquet_path)
    df["date"] = pd.to_datetime(df["date"])

    meta_df = canonical_sku_aggregate(df)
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
    fallback_p = (
        float(np.nanmedian(prices))
        if np.any(np.isfinite(prices) & (prices > 0.0))
        else default_price
    )
    if not np.isfinite(fallback_p) or fallback_p <= 0.0:
        fallback_p = default_price
    origin_prices = np.empty(n_skus, dtype=np.float64)
    for k in range(n_skus):
        fin = np.flatnonzero(np.isfinite(prices[k]) & (prices[k] > 0.0))
        origin_prices[k] = float(prices[k, fin[-1]]) if fin.size > 0 else fallback_p
    meta_df["origin_price"] = origin_prices

    grp_codes = pd.factorize(
        pd.MultiIndex.from_frame(meta_df[["store_id", "category"]]), sort=True
    )[0].astype(np.int32)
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


def _masked_active_weekday_tail(
    sales_hist: np.ndarray, active_hist: np.ndarray, horizon: int
) -> np.ndarray:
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
        return np.maximum(moving_average(sh, ah, window=28, horizon=horizon), 0.0).astype(
            np.float64
        )
    if model_name == "croston_sba":
        return np.maximum(croston_family(sh, ah, variant="sba", horizon=horizon), 0.0).astype(
            np.float64
        )
    if model_name == "tsb_intermittent":
        return np.maximum(tsb_intermittent(sh, ah, horizon=horizon), 0.0).astype(np.float64)
    if model_name == "seasonal_tsb_7":
        return np.maximum(seasonal_tsb_7(sh, ah, panel.group_codes, horizon=horizon), 0.0).astype(
            np.float64
        )
    raise ValueError(f"Unsupported baseline model: {model_name}")


FEATURE_SCHEMA_VERSION = "custom_direct_v2"
MAX_TRAINING_BYTES = 768 * 1024**2
BATCH_ROWS = 32768


def _direct_features(
    panel: CustomPanel,
    sku: np.ndarray,
    origin: np.ndarray,
    step: np.ndarray,
) -> np.ndarray:
    """One row per (SKU, first unseen day, 1-based step). Missing history stays missing."""
    t = origin[:, None] - np.arange(1, 29)
    idx = (sku[:, None], t.clip(min=0))
    observed = (t >= 0) & panel.active_wide[idx]
    history = np.where(observed, panel.sales_wide[idx], np.nan)
    n7 = observed[:, :7].sum(axis=1)
    n28 = observed.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean7 = np.nansum(history[:, :7], axis=1) / n7
        mean28 = np.nansum(history, axis=1) / n28
        std28 = np.sqrt(np.nansum((history - mean28[:, None]) ** 2, axis=1) / n28)
        zero = (history == 0).sum(axis=1) / n28
    dow = (date.fromisoformat(panel.dates[0]).weekday() + origin + step - 1) % 7
    return np.column_stack(
        [
            history[:, 0],
            history[:, 6],
            history[:, 13],
            mean7,
            mean28,
            std28,
            zero,
            dow,
            dow >= 5,
            step,
            panel.group_codes[sku],
        ]
    ).astype(np.float32)


def _step_support(panel: CustomPanel, start: int, end: int, horizon: int) -> list[int]:
    counts = panel.active_wide[:, :end].sum(axis=0)
    return [int(counts[start + h :].sum()) for h in range(horizon)]


def _check_expansion(rows: int) -> None:
    # Budget X/y plus native binning, gradients, Hessians, copies and bounded history scratch.
    estimate = rows * (len(LGBM_CUSTOM_FEATURES) + 1) * 4 * 4 + 64 * 1024**2
    if estimate > MAX_TRAINING_BYTES:
        raise APIError(
            422,
            "training_matrix_too_large",
            f"Expanded LightGBM matrix has {rows:,} rows, estimated {estimate:,} bytes "
            f"exceeds {MAX_TRAINING_BYTES:,}. Reduce horizon, history or SKU count.",
            {"expanded_rows": rows, "estimated_bytes": estimate, "limit_bytes": MAX_TRAINING_BYTES},
        )


def _build_direct_lgbm_matrix(
    panel: CustomPanel,
    t_start: int,
    t_end: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    start = max(t_start, 7)
    rows = sum(_step_support(panel, start, t_end, horizon))
    _check_expansion(rows)
    x = np.empty((rows, len(LGBM_CUSTOM_FEATURES)), dtype=np.float32)
    y = np.empty(rows, dtype=np.float32)
    offset = 0
    for h in range(1, horizon + 1):
        sku, relative = np.nonzero(panel.active_wide[:, start + h - 1 : t_end])
        for i in range(0, len(sku), BATCH_ROWS):
            ids = sku[i : i + BATCH_ROWS]
            origin = relative[i : i + BATCH_ROWS] + start
            end = offset + len(ids)
            x[offset:end] = _direct_features(panel, ids, origin, np.full_like(ids, h))
            y[offset:end] = panel.sales_wide[ids, origin + h - 1]
            offset = end
    return x, y


def _load_optional_lightgbm():
    """Lazily import optional LightGBM (excluded from hardened `.[app]` due to CVE-2026-92786)."""
    try:
        import lightgbm as lgb

        return lgb
    except ImportError as exc:
        raise APIError(
            422,
            "optional_dependency_missing",
            "lgbm_tweedie is not installed in this hardened production runtime (LightGBM <= 4.7.0 is affected by unpatched CVE-2026-92786). Use xgb_tweedie (XGBoost Tweedie p=1.2) instead, or install the optional `local-boost` extra locally.",
        ) from exc


def _predict_lgbm_origin(
    booster: Any, panel: CustomPanel, origin_t: int, horizon: int
) -> np.ndarray:
    out = np.empty((len(panel.meta_df), horizon), dtype=np.float64)
    for i in range(0, out.size, BATCH_ROWS):
        pos = np.arange(i, min(i + BATCH_ROWS, out.size))
        x = _direct_features(panel, pos // horizon, np.full_like(pos, origin_t), pos % horizon + 1)
        out.flat[i : i + len(pos)] = booster.predict(x, num_threads=2)
    return out


def _predict_xgb_origin(
    booster: xgb.Booster, panel: CustomPanel, origin_t: int, horizon: int
) -> np.ndarray:
    out = np.empty((len(panel.meta_df), horizon), dtype=np.float64)
    for i in range(0, out.size, BATCH_ROWS):
        pos = np.arange(i, min(i + BATCH_ROWS, out.size))
        x = _direct_features(panel, pos // horizon, np.full_like(pos, origin_t), pos % horizon + 1)
        dmat = xgb.DMatrix(x, feature_names=LGBM_CUSTOM_FEATURES, missing=np.nan)
        out.flat[i : i + len(pos)] = booster.predict(dmat)
    return out


LGBM_CUSTOM_FEATURES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "rmean_7",
    "rmean_28",
    "rstd_28",
    "zero_prop_28",
    "dow",
    "is_weekend",
    "horizon_step",
    "group_code",
]


FEATURE_DISPLAY_LABELS: dict[str, str] = {
    "lag_1": "Sales Lag (1 day ago)",
    "lag_7": "Sales Lag (7 days ago)",
    "lag_14": "Sales Lag (14 days ago)",
    "rmean_7": "Rolling Mean (7 days)",
    "rmean_28": "Rolling Mean (28 days)",
    "rstd_28": "Rolling Std Dev (28 days)",
    "zero_prop_28": "Zero-Sales Share (28 days)",
    "dow": "Day of Week",
    "is_weekend": "Weekend Indicator",
    "horizon_step": "Forecast Horizon Step",
    "group_code": "Store | Category Group",
}


def explain_custom_xgb(
    parquet_path: Path,
    booster_path: Path,
    *,
    store_id: str | None = None,
    item_id: str | None = None,
    horizon_step: int = 1,
    saved: np.ndarray | None = None,
) -> dict[str, Any]:
    """Native XGBoost gain importance and prediction-level TreeSHAP contributions (`pred_contribs=True`).

    Strictly operates on the uploaded dataset's own `.xgb.json` booster (never reuses M5 SHAP!).
    """
    if not booster_path.exists():
        raise APIError(409, "artifact_integrity_error", "Published booster is missing.")
    try:
        bst = xgb.Booster()
        bst.load_model(str(booster_path))
    except (xgb.core.XGBoostError, OSError, ValueError) as exc:
        raise APIError(409, "artifact_integrity_error", "Invalid native XGBoost booster.") from exc
    fnames = list(bst.feature_names or LGBM_CUSTOM_FEATURES)
    gain_map = bst.get_score(importance_type="gain")
    split_map = bst.get_score(importance_type="weight")
    gains = np.asarray([float(gain_map.get(fn, 0.0)) for fn in fnames], dtype=np.float64)
    splits = np.asarray([int(round(float(split_map.get(fn, 0.0)))) for fn in fnames], dtype=np.int64)
    tot_gain = float(np.sum(gains))
    imp_rows = []
    for fn, g_val, sp_val in zip(fnames, gains, splits, strict=True):
        imp_rows.append(
            {
                "feature": fn,
                "label": FEATURE_DISPLAY_LABELS.get(fn, fn.replace("_", " ").title()),
                "gain": round(float(g_val), 4),
                "gain_share_pct": round(float(g_val / tot_gain * 100.0), 2)
                if tot_gain > 0
                else 0.0,
                "split_count": int(sp_val),
            }
        )
    imp_rows.sort(key=lambda r: (-r["gain"], r["feature"]))

    panel = load_custom_panel(parquet_path)
    t_len = len(panel.dates)
    s_i = resolve_sku_idx(panel.meta_df, store_id, item_id)
    if saved is None:
        saved = np.load(
            booster_path.with_name("forecast_xgb_tweedie.npy"), mmap_mode="r", allow_pickle=False
        )
    if not 1 <= horizon_step <= saved.shape[1]:
        raise APIError(
            422, "horizon_not_trained", "No direct training support for this horizon step."
        )
    tgt_dt = date.fromisoformat(panel.dates[-1]) + timedelta(days=horizon_step)
    x_row = _direct_features(panel, np.array([s_i]), np.array([t_len]), np.array([horizon_step]))
    d_row = xgb.DMatrix(x_row, feature_names=fnames, missing=np.nan)
    raw_pred = float(bst.predict(d_row, output_margin=True)[0])
    pred_units = math.exp(raw_pred)
    saved_units = float(saved[s_i, horizon_step - 1])
    contrib = np.asarray(bst.predict(d_row, pred_contribs=True)[0], dtype=np.float64)
    if not (
        math.isclose(math.fsum(contrib), raw_pred, rel_tol=1e-5, abs_tol=1e-5)
        and math.isclose(pred_units, saved_units, rel_tol=1e-5, abs_tol=1e-5)
    ):
        raise APIError(
            409, "artifact_integrity_error", "Native contributions or saved forecast disagree."
        )
    base_margin = float(contrib[-1])
    c_rows = []
    for fn, fval, cv in zip(fnames, x_row[0], contrib[:-1], strict=True):
        c_rows.append(
            {
                "feature": fn,
                "label": FEATURE_DISPLAY_LABELS.get(fn, fn.replace("_", " ").title()),
                "value": (None if not np.isfinite(float(fval)) else float(fval)),
                "contribution_margin": float(cv),
            }
        )
    c_rows.sort(key=lambda r: (-abs(r["contribution_margin"]), r["feature"]))
    sku_contrib = {
        "store_id": str(panel.meta_df.store_id.iloc[s_i]),
        "item_id": str(panel.meta_df.item_id.iloc[s_i]),
        "horizon_step": int(max(1, horizon_step)),
        "target_date": tgt_dt.isoformat(),
        "base_raw_margin": base_margin,
        "predicted_raw_margin": raw_pred,
        "predicted_units": pred_units,
        "saved_forecast_units": saved_units,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "link_function": "exp",
        "note": (
            "TreeSHAP contributions are computed in XGBoost Tweedie log-link (raw margin) space "
            "using the native `pred_contribs=True` API (additive before exp() link). Non-causal associations only."
        ),
        "contributions": c_rows,
    }

    return {
        "available": True,
        "model_name": "xgb_tweedie",
        "method": "xgboost_native_gain_and_pred_contribs",
        "causal_warning": "Feature importance and TreeSHAP contributions reflect associative model splits, NOT causal effects.",
        "feature_importance": imp_rows,
        "sku_contributions": sku_contrib,
    }


def explain_custom_lgbm(
    parquet_path: Path,
    booster_path: Path,
    *,
    store_id: str | None = None,
    item_id: str | None = None,
    horizon_step: int = 1,
    saved: np.ndarray | None = None,
) -> dict[str, Any]:
    """Native LightGBM gain importance and prediction-level TreeSHAP contributions (`pred_contrib=True`).

    Strictly operates on the uploaded dataset's own `.lgb.txt` booster (never reuses M5 SHAP!).
    """
    if not booster_path.exists():
        raise APIError(409, "artifact_integrity_error", "Published booster is missing.")
    lgb = _load_optional_lightgbm()
    try:
        bst = lgb.Booster(model_file=str(booster_path))
    except lgb.basic.LightGBMError as exc:
        raise APIError(409, "artifact_integrity_error", "Invalid native booster.") from exc
    fnames = list(bst.feature_name())
    gains = np.asarray(bst.feature_importance(importance_type="gain"), dtype=np.float64)
    splits = np.asarray(bst.feature_importance(importance_type="split"), dtype=np.int64)
    tot_gain = float(np.sum(gains))
    imp_rows = []
    for fn, g_val, sp_val in zip(fnames, gains, splits, strict=True):
        imp_rows.append(
            {
                "feature": fn,
                "label": FEATURE_DISPLAY_LABELS.get(fn, fn.replace("_", " ").title()),
                "gain": round(float(g_val), 4),
                "gain_share_pct": round(float(g_val / tot_gain * 100.0), 2)
                if tot_gain > 0
                else 0.0,
                "split_count": int(sp_val),
            }
        )
    imp_rows.sort(key=lambda r: (-r["gain"], r["feature"]))

    # Optional prediction-level contributions for the requested (or highest-volume) SKU at horizon_step
    panel = load_custom_panel(parquet_path)
    t_len = len(panel.dates)
    s_i = resolve_sku_idx(panel.meta_df, store_id, item_id)
    if saved is None:
        saved = np.load(
            booster_path.with_name("forecast_lgbm_tweedie.npy"), mmap_mode="r", allow_pickle=False
        )
    if not 1 <= horizon_step <= saved.shape[1]:
        raise APIError(
            422, "horizon_not_trained", "No direct training support for this horizon step."
        )
    tgt_dt = date.fromisoformat(panel.dates[-1]) + timedelta(days=horizon_step)
    x_row = _direct_features(panel, np.array([s_i]), np.array([t_len]), np.array([horizon_step]))
    raw_pred = float(bst.predict(x_row, raw_score=True, num_threads=2)[0])
    pred_units = math.exp(raw_pred)
    saved_units = float(saved[s_i, horizon_step - 1])
    contrib = np.asarray(bst.predict(x_row, pred_contrib=True, num_threads=2)[0], dtype=np.float64)
    if not (
        math.isclose(math.fsum(contrib), raw_pred, rel_tol=1e-9, abs_tol=1e-9)
        and math.isclose(pred_units, saved_units, rel_tol=1e-6, abs_tol=1e-6)
    ):
        raise APIError(
            409, "artifact_integrity_error", "Native contributions or saved forecast disagree."
        )
    base_margin = float(contrib[-1])
    c_rows = []
    for fn, fval, cv in zip(fnames, x_row[0], contrib[:-1], strict=True):
        c_rows.append(
            {
                "feature": fn,
                "label": FEATURE_DISPLAY_LABELS.get(fn, fn.replace("_", " ").title()),
                "value": (None if not np.isfinite(float(fval)) else float(fval)),
                "contribution_margin": float(cv),
            }
        )
    c_rows.sort(key=lambda r: (-abs(r["contribution_margin"]), r["feature"]))
    sku_contrib = {
        "store_id": str(panel.meta_df.store_id.iloc[s_i]),
        "item_id": str(panel.meta_df.item_id.iloc[s_i]),
        "horizon_step": int(max(1, horizon_step)),
        "target_date": tgt_dt.isoformat(),
        "base_raw_margin": base_margin,
        "predicted_raw_margin": raw_pred,
        "predicted_units": pred_units,
        "saved_forecast_units": saved_units,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "link_function": "exp",
        "note": (
            "TreeSHAP contributions are computed in LightGBM Tweedie log-link (raw margin) space "
            "using the native `pred_contrib=True` API (additive before exp() link). Non-causal associations only."
        ),
        "contributions": c_rows,
    }

    return {
        "available": True,
        "model_name": "lgbm_tweedie",
        "method": "lightgbm_native_gain_and_pred_contrib",
        "causal_warning": "Feature importance and TreeSHAP contributions reflect associative model splits, NOT causal effects.",
        "feature_importance": imp_rows,
        "sku_contributions": sku_contrib,
    }


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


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
    """Compatibility entry point for the worker's fenced, one-experiment attempt directory."""
    with staged_training(
        parquet_path,
        models_dir,
        requested_models=requested_models,
        horizon_days=horizon_days,
        validation_days=validation_days,
        seed=seed,
        num_boost_round=num_boost_round,
    ) as out:
        return out


@contextmanager
def staged_training(
    parquet_path: Path,
    models_dir: Path,
    *,
    requested_models: list[str],
    horizon_days: int,
    validation_days: int,
    seed: int,
    num_boost_round: int,
    expected_sha256: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Let the caller flush pending rows, then rename. Only a subsequent commit makes them visible."""
    models_dir.parent.mkdir(parents=True, exist_ok=True)
    if models_dir.exists():
        raise APIError(409, "experiment_exists", "Refusing to overwrite an existing training run.")
    with tempfile.TemporaryDirectory(dir=models_dir.parent, prefix=".staging-") as tmp:
        stage = Path(tmp)
        digest = expected_sha256 or sha256_file(parquet_path)
        out = _train_staged(
            parquet_path,
            stage,
            requested_models=requested_models,
            horizon_days=horizon_days,
            validation_days=validation_days,
            seed=seed,
            num_boost_round=num_boost_round,
            parquet_sha256=digest,
        )
        if sha256_file(parquet_path) != digest:
            raise APIError(
                409, "artifact_integrity_error", "Canonical data changed during training."
            )
        for art in out["artifacts"]:
            art["artifact_path"] = models_dir / art["artifact_path"].name
        yield out
        stage.rename(models_dir)


def _train_staged(
    parquet_path: Path,
    models_dir: Path,
    *,
    requested_models: list[str],
    horizon_days: int,
    validation_days: int,
    seed: int,
    num_boost_round: int,
    parquet_sha256: str,
) -> dict[str, Any]:
    """Train supported baselines + optional LightGBM Tweedie on custom data (chronological split!)."""
    panel = load_custom_panel(parquet_path)
    n_skus, t_len = panel.sales_wide.shape
    val_days = min(int(validation_days), max(t_len // 3, 1))
    eval_h = min(int(horizon_days), val_days)
    # Align validation window strictly to the FINAL `eval_h` days so simulate_custom_inventory(..., eval_days=eval_h) matches!
    origin_t = t_len - eval_h
    if origin_t < 1:
        raise APIError(
            422, "insufficient_history", "Training requires at least two distinct calendar days."
        )

    y_eval = panel.sales_wide[:, origin_t:t_len]
    keys_sha = sku_digest(panel.meta_df)
    support = _step_support(panel, 14, t_len, horizon_days)
    has_positive_labels = np.any(panel.sales_wide[:, 14:origin_t] > 0)
    if any(m in requested_models for m in ("xgb_tweedie", "lgbm_tweedie")) and origin_t >= 28 and has_positive_labels:
        # Fail fast if a GBDT is the only requested model; if baselines are also requested,
        # record skipped_matrix_too_large below so baselines still train cleanly.
        if len(requested_models) == 1:
            _check_expansion(sum(support))
    if np.max(panel.sales_wide) > np.finfo(np.float32).max:
        raise APIError(422, "invalid_quantity", "Quantity exceeds finite forecast precision.")

    model_results: list[dict[str, Any]] = []
    forecasts_saved: dict[str, str] = {}
    artifacts_to_register: list[dict[str, Any]] = []

    for mname in requested_models:
        started = perf_counter()
        m_eval = panel.active_wide[:, origin_t:t_len].copy()
        is_xgb = mname == "xgb_tweedie"
        is_lgb = mname == "lgbm_tweedie"
        is_gbdt = is_xgb or is_lgb
        if is_gbdt:
            label = "XGBoost" if is_xgb else "LightGBM"
            validation_support = _step_support(panel, 14, origin_t, eval_h)
            m_eval[:, np.array(validation_support) == 0] = False
            if origin_t < 28:
                model_results.append(
                    {
                        "model_name": mname,
                        "status": "skipped_insufficient_history",
                        "reason": f"{label} requires >= 28 training days; dataset has {origin_t} pre-validation days.",
                        "metrics": None,
                    }
                )
                continue
            if any(validation_support) and not has_positive_labels:
                model_results.append(
                    {
                        "model_name": mname,
                        "status": "skipped_all_zero_labels",
                        "reason": "Tweedie requires positive training labels.",
                        "metrics": None,
                    }
                )
                continue
            if sum(validation_support) < 20:
                model_results.append(
                    {
                        "model_name": mname,
                        "status": "skipped_insufficient_rows",
                        "reason": f"{label} requires >= 20 training examples; got {sum(validation_support)}.",
                        "metrics": None,
                    }
                )
                continue
            try:
                _check_expansion(sum(support))
            except APIError as exc:
                if len(requested_models) == 1:
                    raise
                model_results.append(
                    {
                        "model_name": mname,
                        "status": "skipped_matrix_too_large",
                        "reason": exc.message,
                        "metrics": None,
                    }
                )
                continue
            if is_xgb:
                x_tr, y_tr = _build_direct_lgbm_matrix(
                    panel, t_start=14, t_end=origin_t, horizon=eval_h
                )
                dm = xgb.DMatrix(x_tr, label=y_tr, feature_names=LGBM_CUSTOM_FEATURES, missing=np.nan)
                xgb_params: dict[str, Any] = {
                    "objective": "reg:tweedie",
                    "tweedie_variance_power": 1.2,
                    "learning_rate": 0.05,
                    "max_depth": 4,
                    "min_child_weight": max(1.0, min(10.0, len(y_tr) / 50.0)),
                    "tree_method": "hist",
                    "seed": seed,
                    "nthread": 2,
                    "verbosity": 0,
                }
                bst_x = xgb.train(xgb_params, dm, num_boost_round=num_boost_round)
                val_pred = _predict_xgb_origin(bst_x, panel, origin_t=origin_t, horizon=eval_h)
                del bst_x, dm, x_tr, y_tr
                x_full, y_full = _build_direct_lgbm_matrix(
                    panel, t_start=14, t_end=t_len, horizon=horizon_days
                )
                dm_full = xgb.DMatrix(
                    x_full, label=y_full, feature_names=LGBM_CUSTOM_FEATURES, missing=np.nan
                )
                bst_x_full = xgb.train(xgb_params, dm_full, num_boost_round=num_boost_round)
                fut_pred = _predict_xgb_origin(
                    bst_x_full, panel, origin_t=t_len, horizon=sum(n > 0 for n in support)
                )
                booster_path = models_dir / f"{mname}.xgb.json"
                models_dir.mkdir(parents=True, exist_ok=True)
                bst_x_full.save_model(str(booster_path))
                b_sha = sha256_file(booster_path)
                train_rows = int(len(y_full))
                del bst_x_full, dm_full, x_full, y_full
                art_fmt = "xgb_json"
                art_path = booster_path
            else:
                lgb = _load_optional_lightgbm()
                x_tr, y_tr = _build_direct_lgbm_matrix(
                    panel, t_start=14, t_end=origin_t, horizon=eval_h
                )
                ds = lgb.Dataset(
                    x_tr, label=y_tr, feature_name=LGBM_CUSTOM_FEATURES, free_raw_data=True
                )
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
                del bst, ds, x_tr, y_tr
                # Refit on full history strictly for future horizon forecasts (separate artifact!)
                x_full, y_full = _build_direct_lgbm_matrix(
                    panel, t_start=14, t_end=t_len, horizon=horizon_days
                )
                ds_full = lgb.Dataset(
                    x_full, label=y_full, feature_name=LGBM_CUSTOM_FEATURES, free_raw_data=True
                )
                bst_full = lgb.train(params, ds_full, num_boost_round=num_boost_round)
                fut_pred = _predict_lgbm_origin(
                    bst_full, panel, origin_t=t_len, horizon=sum(n > 0 for n in support)
                )

                booster_path = models_dir / f"{mname}.lgb.txt"
                models_dir.mkdir(parents=True, exist_ok=True)
                bst_full.save_model(str(booster_path))
                b_sha = sha256_file(booster_path)
                train_rows = int(len(y_full))
                del bst_full, ds_full, x_full, y_full
                art_fmt = "lgb_txt"
                art_path = booster_path
        else:
            val_pred = _predict_baseline_model(mname, panel, origin_t=origin_t, horizon=eval_h)
            fut_pred = _predict_baseline_model(mname, panel, origin_t=t_len, horizon=horizon_days)
            param_path = models_dir / f"{mname}_meta.json"
            models_dir.mkdir(parents=True, exist_ok=True)
            param_path.write_text(
                json.dumps(
                    {"model_name": mname, "horizon_days": horizon_days, "origin_days": t_len},
                    indent=2,
                ),
                encoding="utf-8",
            )
            b_sha = sha256_file(param_path)
            train_rows = int(np.sum(panel.active_wide[:, :origin_t]))
            art_fmt = "json_params"
            art_path = param_path

        # Evaluate strictly on observed (non-missing-calendar-date!) validation cells
        yt_flat = y_eval[m_eval]
        yp_flat = val_pred[m_eval]
        if yt_flat.size == 0:
            model_results.append(
                {
                    "model_name": mname,
                    "status": "skipped_empty_validation",
                    "reason": "Selected validation window contains zero observed (non-missing) demand rows.",
                    "metrics": None,
                }
            )
            continue
        if any(
            not np.isfinite(a).all() or np.any(a < 0) or a.max() > np.finfo(np.float32).max
            for a in (fut_pred, val_pred)
        ):
            raise APIError(
                422, "invalid_forecast", "Model produced invalid or unrepresentable predictions."
            )
        pts = compute_point_metrics(yt_flat, yp_flat)
        pts["rmse_unrounded"] = float(np.sqrt(np.mean(np.square(yt_flat - yp_flat))))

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
            "residual_quantiles": {
                "q10": round(q10, 4),
                "q50": round(q50, 4),
                "q90": round(q90, 4),
                "q95": round(q95, 4),
            },
            "p10_p90_coverage": round(interval_coverage(yt_flat, lo_v, hi_v), 4),
            "p10_p90_width": round(interval_width(lo_v, hi_v), 4),
            "winkler_score_80": round(interval_score(yt_flat, lo_v, hi_v, alpha=0.20), 4),
            "pinball_p10": round(pinball_loss(yt_flat, lo_v, 0.10), 4),
            "pinball_p50": round(pinball_loss(yt_flat, mid_v, 0.50), 4),
            "pinball_p90": round(pinball_loss(yt_flat, hi_v, 0.90), 4),
            "pinball_p95": round(pinball_loss(yt_flat, p95_v, 0.95), 4),
            "note": "In-sample empirical residual quantiles from chronological validation window (diagnostic, not out-of-sample conformal).",
        }

        fut_path = models_dir / f"forecast_{mname}.npy"
        _save_npy_atomic(fut_path, fut_pred.astype(np.float32))
        val_path = models_dir / f"val_pred_{mname}.npy"
        _save_npy_atomic(val_path, val_pred.astype(np.float32))
        # Persist exact date alignment metadata & future horizon metadata (Review 017 H / Phase 7G)
        (models_dir / f"forecast_{mname}_meta.json").write_text(
            json.dumps(
                {
                    "model_name": mname,
                    "n_skus": int(n_skus),
                    "origin_date": panel.dates[t_len - 1],
                    "trained_horizon_days": int(fut_pred.shape[1]),
                    "validation_days": int(eval_h),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (models_dir / f"val_pred_{mname}_meta.json").write_text(
            json.dumps(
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

        features = LGBM_CUSTOM_FEATURES if is_gbdt else ["history_quantity"]
        run_info = {
            "forecast_origin_date": panel.dates[-1],
            "trained_horizon_days": int(fut_pred.shape[1]),
            "training_rows_by_step": support if is_gbdt else None,
            "validation_days": eval_h,
            "validation_origin_date": panel.dates[origin_t - 1],
            "validation_start_date": panel.dates[origin_t],
            "validation_end_date": panel.dates[-1],
            "validation_samples_by_step": m_eval.sum(axis=0).tolist(),
            "evaluated_sample_count": int(m_eval.sum()),
            "calibration_method": "pooled_validation_residual_quantiles",
            "feature_schema_version": FEATURE_SCHEMA_VERSION if is_gbdt else "history_v1",
        }
        components = [
            art_path,
            fut_path,
            val_path,
            models_dir / f"forecast_{mname}_meta.json",
            models_dir / f"val_pred_{mname}_meta.json",
        ]
        manifest = {
            **run_info,
            "model_name": mname,
            "parquet_sha256": parquet_sha256,
            "sku_keys_sha256": keys_sha,
            "n_skus": n_skus,
            "feature_cols": features,
            "files": {file.name: sha256_file(file) for file in components},
        }
        manifest_path = models_dir / f"{mname}_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, allow_nan=False, sort_keys=True), encoding="utf-8"
        )
        metrics_full = {
            **pts,
            "training_seconds": perf_counter() - started,
            "artifact_bytes": art_path.stat().st_size,
            **run_info,
            "manifest_sha256": sha256_file(manifest_path),
            "calibration": calibration,
            "horizon_evaluated_days": eval_h,
        }
        _require_finite(metrics_full)
        model_results.append(
            {
                "model_name": mname,
                "status": "trained",
                "artifact_format": art_fmt,
                "artifact_sha256": b_sha,
                "train_rows": train_rows,
                "metrics": metrics_full,
            }
        )
        artifacts_to_register.append(
            {
                "model_name": mname,
                "artifact_format": art_fmt,
                "artifact_path": art_path,
                "artifact_sha256": b_sha,
                "metrics": metrics_full,
                "feature_cols": features,
                "train_rows": train_rows,
            }
        )

    # Rank trained models honestly by RMSE
    trained = [r for r in model_results if r["status"] == "trained" and r["metrics"] is not None]
    ranked = sorted(trained, key=lambda r: (r["metrics"]["rmse_unrounded"], r["model_name"]))
    best_model = ranked[0]["model_name"] if ranked else None

    from optidemand.api.services.ingestion import FORECAST_FEATURE_USAGE_DISCLOSURE

    return {
        "dataset_scope": "custom_upload",
        "n_skus": n_skus,
        "total_calendar_days": t_len,
        "train_origin_day_index": origin_t,
        "train_origin_date": panel.dates[origin_t - 1],
        "forecast_origin_date": panel.dates[t_len - 1],
        "requested_validation_days": int(validation_days),
        "validation_days": eval_h,
        "validation_days_note": (
            f"Validation window capped to {eval_h}d (min of horizon_days={horizon_days}, validation_days={validation_days}, and available history)."
            if eval_h != int(validation_days)
            else None
        ),
        "horizon_days": horizon_days,
        "ranking_criterion": "rmse",
        "ranking_note": "best_model_by_rmse minimizes validation RMSE; lowest simulated inventory cost or WMAPE may differ.",
        "best_model_by_rmse": best_model,
        "feature_usage_disclosure": FORECAST_FEATURE_USAGE_DISCLOSURE,
        "model_results": model_results,
        "artifacts": artifacts_to_register,
        "forecasts_saved": forecasts_saved,
    }


def _require_finite(data: dict[str, Any]) -> None:
    try:
        json.dumps(data, allow_nan=False)
    except ValueError as exc:
        raise APIError(422, "nonfinite_metrics", "Evaluation produced non-finite metrics.") from exc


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
            if mname == "xgb_tweedie":
                fold_metrics[mname] = {"status": "use_train_endpoint_for_xgb"}
                continue
            if mname == "lgbm_tweedie":
                fold_metrics[mname] = {"status": "use_train_endpoint_for_lgbm"}
                continue
            if not mt.any():
                fold_metrics[mname] = {
                    "status": "skipped_empty_validation",
                    "n": 0,
                    **dict.fromkeys(
                        ("mae", "rmse", "bias", "wmape", "pct_bias", "actual_sum", "pred_sum")
                    ),
                }
                continue
            yp = _predict_baseline_model(mname, panel, origin_t=origin_t, horizon=eff_h)
            fold_metrics[mname] = compute_point_metrics(yt[mt], yp[mt])
        _require_finite(fold_metrics)
        folds_out.append(
            {
                "fold": f_i + 1,
                "origin_date": panel.dates[origin_t - 1],
                "eval_start": panel.dates[origin_t],
                "eval_end": panel.dates[origin_t + eff_h - 1],
                "metrics": fold_metrics,
            }
        )

    return {
        "dataset_scope": "custom_upload",
        "horizon_days": eff_h,
        "folds_evaluated": len(folds_out),
        "folds": folds_out,
    }


@dataclass(frozen=True)
class ArtifactBundle:
    row: ModelArtifact
    primary: Path
    meta: dict[str, Any]
    forecast: np.ndarray
    validation: np.ndarray

    @property
    def identity(self) -> dict[str, Any]:
        r = self.row
        return {
            "dataset_id": r.dataset_id,
            "dataset_version": r.dataset_version,
            "model_name": r.model_name,
            "model_artifact_id": r.id,
            "experiment_id": r.experiment_id,
            "artifact_sha256": r.artifact_sha256,
            "manifest_sha256": r.metrics_json["manifest_sha256"],
            "forecast_origin_date": self.meta["forecast_origin_date"],
            "trained_horizon_days": self.meta["trained_horizon_days"],
            "validation_days": self.meta["validation_days"],
        }


def verified_parquet(storage: IsolatedStorage, ver: DatasetVersion) -> Path:
    try:
        if storage.verify_sha256(ver.parquet_relpath, ver.parquet_sha256):
            return storage.resolve_safe(ver.parquet_relpath)
    except OSError:
        pass
    raise APIError(409, "artifact_integrity_error", "Canonical Parquet SHA-256 mismatch.")


def _verified_bundle(
    storage: IsolatedStorage, ver: DatasetVersion, row: ModelArtifact, catalog: Catalog
) -> ArtifactBundle:
    """Authenticate before parsing, including files not consumed by this endpoint."""
    try:
        primary = storage.resolve_safe(row.artifact_relpath)
        name = row.model_name
        is_xgb = name == "xgb_tweedie"
        is_lgb = name == "lgbm_tweedie"
        native = is_xgb or is_lgb
        expected_name = (
            f"{name}.xgb.json" if is_xgb else f"{name}.lgb.txt" if is_lgb else f"{name}_meta.json"
        )
        expected_fmt = "xgb_json" if is_xgb else "lgb_txt" if is_lgb else "json_params"
        if (
            name not in SUPPORTED_MODELS
            or primary.name != expected_name
            or row.artifact_format != expected_fmt
        ):
            raise ValueError("primary")
        directory = primary.parent
        manifest = directory / f"{name}_manifest.json"
        if manifest.is_symlink() or sha256_file(manifest) != row.metrics_json["manifest_sha256"]:
            raise ValueError("manifest")
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        f, v = f"forecast_{name}", f"val_pred_{name}"
        components = [primary.name, f"{f}.npy", f"{v}.npy", f"{f}_meta.json", f"{v}_meta.json"]
        for component in components:
            path = directory / component
            if path.is_symlink() or sha256_file(path) != meta["files"][component]:
                raise ValueError("companion")
        n = catalog.ranked.num_rows
        h, days = meta["trained_horizon_days"], meta["validation_days"]
        last = date.fromisoformat(catalog.end)
        val_origin = last - timedelta(days=days)
        if native:
            support = meta["training_rows_by_step"]
            if not (
                all(c > 0 for c in support[:h])
                and len(support) >= h
                and sum(support) == row.train_rows
            ):
                raise ValueError("training support")
        if not (
            1 <= h <= 28
            and 1 <= days <= 28
            and meta["n_skus"] == n
            and meta["model_name"] == name
            and meta["files"][primary.name] == row.artifact_sha256
            and meta["parquet_sha256"] == ver.parquet_sha256
            and meta["sku_keys_sha256"] == catalog.keys_sha256
            and meta["feature_cols"]
            == row.feature_cols_json
            == (LGBM_CUSTOM_FEATURES if native else ["history_quantity"])
            and meta["feature_schema_version"]
            == (FEATURE_SCHEMA_VERSION if native else "history_v1")
            and meta["forecast_origin_date"] == meta["validation_end_date"] == catalog.end
            and meta["validation_origin_date"] == val_origin.isoformat()
            and meta["validation_start_date"] == (val_origin + timedelta(days=1)).isoformat()
            and len(meta["validation_samples_by_step"]) == days
            and sum(meta["validation_samples_by_step"]) == meta["evaluated_sample_count"]
            and (not native or sum(c > 0 for c in meta["training_rows_by_step"]) == h)
        ):
            raise ValueError("schema or origin")
        for stem, origin, width, key in [
            (f, catalog.end, h, "trained_horizon_days"),
            (v, val_origin.isoformat(), days, "eval_days"),
        ]:
            info = json.loads((directory / f"{stem}_meta.json").read_text(encoding="utf-8"))
            if stem == f and info["validation_days"] != days:
                raise ValueError("validation length")
            if stem == v and (
                info["eval_start_date"] != meta["validation_start_date"]
                or info["eval_end_date"] != meta["validation_end_date"]
            ):
                raise ValueError("validation dates")
            if (
                info["origin_date"] != origin
                or info["n_skus"] != n
                or info[key] != width
                or info["model_name"] != name
            ):
                raise ValueError("alignment")

        def load(stem: str, width: int) -> np.ndarray:
            arr = np.load(directory / f"{stem}.npy", allow_pickle=False, mmap_mode="r")
            if (
                arr.shape != (n, width)
                or arr.dtype != np.float32
                or not np.isfinite(arr).all()
                or (arr < 0).any()
            ):
                raise ValueError("array")
            return arr

        return ArtifactBundle(row, primary, meta, load(f, h), load(v, days))
    except (
        APIError,
        OSError,
        ValueError,
        IndexError,
        TypeError,
        KeyError,
        EOFError,
        OverflowError,
        AttributeError,
    ) as exc:
        raise APIError(
            409,
            "artifact_integrity_error",
            "Published model bundle failed verification. Retrain this model.",
        ) from exc


def resolve_artifacts(
    storage: IsolatedStorage,
    repo: ExperimentRepository,
    ver: DatasetVersion,
    *,
    model_name: str | None = None,
    model_artifact_id: str | None = None,
    latest_only: bool = True,
    single: bool = False,
) -> tuple[Path, Catalog, list[ArtifactBundle]]:
    rows = repo.select_models(
        ver.owner_id,
        ver.dataset_id,
        ver.version,
        model_name=model_name,
        model_artifact_id=model_artifact_id,
        latest_only=latest_only,
    )
    if single and rows:
        preferred = ["xgb_tweedie", "lgbm_tweedie", "seasonal_tsb_7", "seasonal_naive_7"]
        rows = [
            min(
                rows,
                key=lambda r: (
                    preferred.index(r.model_name) if r.model_name in preferred else len(preferred)
                ),
            )
        ]
    path = verified_parquet(storage, ver)
    catalog = get_catalog(path, (ver.owner_id, ver.dataset_id, ver.version, ver.parquet_sha256))
    return path, catalog, [_verified_bundle(storage, ver, row, catalog) for row in rows]


@dataclass(frozen=True)
class ForecastLoadResult:
    """Explicit forecast provenance and horizon-integrity metadata (Phase 7G)."""

    preds: np.ndarray
    model_requested: str | None
    model_used: str
    trained_horizon_days: int | None
    requested_horizon_days: int
    directly_predicted_days: int
    extrapolated_days: int
    extension_method: str
    fallback_used: bool
    fallback_reason: str | None
    forecast_provenance: str
    interval_calibration_applicable: bool
    origin_date: str | None

    def as_meta(self) -> dict[str, Any]:
        return {
            "model_requested": self.model_requested,
            "model_used": self.model_used,
            "trained_horizon_days": self.trained_horizon_days,
            "requested_horizon_days": self.requested_horizon_days,
            "directly_predicted_days": self.directly_predicted_days,
            "extrapolated_days": self.extrapolated_days,
            "extension_method": self.extension_method,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "forecast_provenance": self.forecast_provenance,
            "interval_calibration_applicable": self.interval_calibration_applicable,
            "forecast_origin_date": self.origin_date,
        }


def load_forecast_with_metadata(
    panel: CustomPanel,
    models_dir: Path | None,
    requested_model: str | None,
    horizon_days: int,
    *,
    bundle: ArtifactBundle | None = None,
    include_extension: bool = True,
    strict_model: bool = False,
    strict_horizon: bool = False,
) -> ForecastLoadResult:
    """Load saved custom forecast with strict, transparent horizon integrity (NO pickle!).

    Never silently repeats forecast tails with `fallback_used=False`.
    When `requested_horizon_days > trained_horizon_days`:
      - `strict_horizon=True`: raises HTTP 422 `horizon_not_trained`.
      - `strict_horizon=False`: explicitly sets `fallback_used=True`, `extrapolated_days > 0`,
        `extension_method='periodic_7d_tail_repeat'`, `interval_calibration_applicable=False`.
    """
    if requested_model is not None and requested_model not in SUPPORTED_MODELS:
        raise APIError(400, "unsupported_model", f"Unsupported model '{requested_model}'.")
    req_h = int(horizon_days)
    arr = None
    validation_days = 0
    if bundle is not None:
        if requested_model is not None and requested_model != bundle.row.model_name:
            raise APIError(
                422, "artifact_model_mismatch", "Artifact does not belong to the requested model."
            )
        m = bundle.row.model_name
        arr = bundle.forecast
        validation_days = bundle.meta["validation_days"]
    elif models_dir is not None:
        # Compatibility for inventory and unpublished full-workflow attempts only.
        for m in (
            [requested_model]
            if requested_model
            else ["xgb_tweedie", "lgbm_tweedie", "seasonal_tsb_7", "seasonal_naive_7"]
        ):
            fp = models_dir / f"forecast_{m}.npy"
            fm = models_dir / f"forecast_{m}_meta.json"
            if not fp.exists():
                continue
            try:
                if fp.is_symlink() or fm.is_symlink():
                    raise ValueError("unexpected symlink")
                arr = np.load(fp, allow_pickle=False, mmap_mode="r")
                if (
                    arr.ndim != 2
                    or len(arr) != len(panel.meta_df)
                    or not arr.shape[1]
                    or not np.isfinite(arr).all()
                ):
                    raise ValueError("shape")
                if fm.exists():
                    info = json.loads(fm.read_text(encoding="utf-8"))
                    if info["origin_date"] != panel.dates[-1]:
                        raise ValueError("origin")
                    validation_days = int(info.get("validation_days", 0))
            except (OSError, TypeError, KeyError, ValueError, EOFError) as exc:
                raise APIError(
                    409, "artifact_integrity_error", "Invalid forecast array or metadata."
                ) from exc
            break
    if arr is not None:
        trained_h = int(arr.shape[1])
        direct = min(trained_h, req_h)
        if strict_horizon and direct < req_h:
            raise APIError(
                422,
                "horizon_not_trained",
                f"Model '{m}' covers {trained_h} of {req_h} requested days.",
                {
                    "model_name": m,
                    "trained_horizon_days": trained_h,
                    "requested_horizon_days": req_h,
                },
            )
        need = req_h - direct if include_extension else 0
        period = min(7, trained_h)
        preds = arr[:, :direct]
        if need:
            tail = np.tile(arr[:, -period:], (1, math.ceil(need / period)))[:, :need]
            preds = np.concatenate([preds, tail], axis=1)
        return ForecastLoadResult(
            preds=np.maximum(preds.astype(np.float64), 0.0),
            model_requested=requested_model,
            model_used=m,
            trained_horizon_days=trained_h,
            requested_horizon_days=req_h,
            directly_predicted_days=direct,
            extrapolated_days=need,
            extension_method=f"periodic_{period}d_tail_repeat" if need else "none",
            fallback_used=bool(need),
            fallback_reason=f"Requested horizon exceeds direct support. Repeat the final {period} predicted day(s) without calibration."
            if need
            else None,
            forecast_provenance="saved_model_with_tail_extrapolation"
            if need
            else "saved_direct_model_forecast",
            interval_calibration_applicable=not need and direct <= validation_days,
            origin_date=panel.dates[-1],
        )

    if strict_horizon:
        raise APIError(
            422,
            "horizon_not_trained",
            f"No saved direct forecast artifact available covering {req_h} day(s) for model {requested_model!r}.",
            {
                "model_requested": requested_model,
                "requested_horizon_days": req_h,
                "suggestion": f"Train a model with horizon_days >= {req_h} or pass strict_horizon=false.",
            },
        )

    if strict_model and requested_model is not None:
        raise APIError(
            422,
            "model_not_available",
            f"Requested model '{requested_model}' has no valid saved forecast artifact for this dataset version.",
            {
                "model_requested": requested_model,
                "suggestion": "Train the requested model via POST /train first or set strict_model=false.",
            },
        )

    fb = _predict_baseline_model(
        "seasonal_naive_7", panel, origin_t=panel.sales_wide.shape[1], horizon=req_h
    )
    reason = (
        f"No saved forecast artifact found for requested model '{requested_model}'; used causal seasonal_naive_7."
        if requested_model
        else "No saved forecast artifact found for this dataset version; used causal seasonal_naive_7."
    )
    return ForecastLoadResult(
        preds=fb,
        model_requested=requested_model,
        model_used="seasonal_naive_7",
        trained_horizon_days=None,
        requested_horizon_days=req_h,
        directly_predicted_days=0,
        extrapolated_days=req_h,
        extension_method="causal_seasonal_naive_7_fallback",
        fallback_used=True,
        fallback_reason=reason,
        forecast_provenance="causal_seasonal_naive_7_fallback",
        interval_calibration_applicable=False,
        origin_date=panel.dates[-1] if panel.dates else None,
    )


def load_or_fallback_forecast(
    panel: CustomPanel,
    models_dir: Path,
    requested_model: str | None,
    horizon_days: int,
) -> tuple[np.ndarray, str, bool]:
    """Compatibility wrapper returning (preds, model_used, fallback_used)."""
    res = load_forecast_with_metadata(panel, models_dir, requested_model, horizon_days)
    return res.preds, res.model_used, res.fallback_used
