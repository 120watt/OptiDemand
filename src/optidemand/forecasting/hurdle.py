"""Two-stage Hurdle intermittent demand model and seasonality-aware TSB baseline."""

from __future__ import annotations

import gc
from typing import Any

import numpy as np

from optidemand.forecasting.baselines import tsb_intermittent


def seasonal_tsb_7(
    sales_hist: np.ndarray,
    active_mask_hist: np.ndarray,
    group_codes: np.ndarray,
    alpha_d: float = 0.10,
    alpha_p: float = 0.08,
    dow_window_weeks: int = 12,
    shrinkage: float = 0.5,
    horizon: int = 28,
) -> np.ndarray:
    """TSB intermittent baseline modulated by strictly causal store×category weekday indices.

    Avoids artificial randomness: applies genuine trailing weekday seasonality learned
    strictly from `d_num <= origin_d` per group, shrunk gently toward 1.0 for stability.
    """
    base = tsb_intermittent(sales_hist, active_mask_hist, alpha_d=alpha_d, alpha_p=alpha_p, horizon=horizon)
    t_len = sales_hist.shape[1]
    win = min(t_len, dow_window_weeks * 7)
    if win < 14:
        return base

    tail_s = np.maximum(sales_hist[:, -win:].astype(np.float64), 0.0)
    tail_m = active_mask_hist[:, -win:]
    # Day position within the trailing window mapped modulo 7 relative to horizon step h
    pos_mod = np.arange(t_len - win, t_len) % 7
    fut_mod = np.arange(t_len, t_len + horizon) % 7

    n_groups = int(np.max(group_codes)) + 1
    out = base.copy().astype(np.float64)
    for g in range(n_groups):
        sel = group_codes == g
        gs = tail_s[sel]
        gm = tail_m[sel]
        if not np.any(gm):
            continue
        overall_mean = float(np.sum(np.where(gm, gs, 0.0)) / max(np.sum(gm), 1))
        if overall_mean <= 1e-8:
            continue
        dow_idx = np.ones(7, dtype=np.float64)
        for d_mod in range(7):
            col_mask = pos_mod == d_mod
            dm = gm[:, col_mask]
            ds = gs[:, col_mask]
            if np.any(dm):
                d_mean = float(np.sum(np.where(dm, ds, 0.0)) / max(np.sum(dm), 1))
                raw_ratio = d_mean / overall_mean
                # Conservative shrinkage toward 1.0 prevents noisy spikes
                dow_idx[d_mod] = 1.0 + shrinkage * (raw_ratio - 1.0)
        # Re-normalize so average multiplier over a 7-day cycle is exactly 1.0 (preserves TSB unbiasedness!)
        dow_idx = np.clip(dow_idx, 0.5, 1.8)
        dow_idx /= float(np.mean(dow_idx))
        out[sel] *= dow_idx[fut_mod][None, :]

    return np.maximum(out, 0.0).astype(np.float32)


def train_and_predict_hurdle_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: np.ndarray,
    feature_names: list[str],
    cat_indices: list[int],
    num_boost_round_cls: int = 160,
    num_boost_round_reg: int = 160,
    seed: int = 42,
    num_threads: int = 6,
) -> dict[str, Any]:
    """Fit two-stage Hurdle LightGBM: E[y] = P(y > 0) * E[y | y > 0]."""
    import lightgbm as lgb

    y_bin = (y_tr > 0.0).astype(np.float32)

    # Stage 1: Occurrence classifier P(sales > 0)
    d_cls = lgb.Dataset(X_tr, label=y_bin, feature_name=feature_names, categorical_feature=cat_indices, free_raw_data=False)
    cls_params: dict[str, Any] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 150,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "max_bin": 63,
        "force_col_wise": True,
        "num_threads": num_threads,
        "seed": seed,
        "verbose": -1,
    }
    bst_cls = lgb.train(cls_params, d_cls, num_boost_round=num_boost_round_cls)
    del d_cls
    gc.collect()
    prob_pos = np.clip(bst_cls.predict(X_eval), 0.0, 1.0).astype(np.float32)
    del bst_cls
    gc.collect()

    # Stage 2: Conditional positive demand regressor E[sales | sales > 0]
    pos_mask = y_tr > 0.0
    X_pos = X_tr[pos_mask]
    y_pos = y_tr[pos_mask]
    d_reg = lgb.Dataset(X_pos, label=y_pos, feature_name=feature_names, categorical_feature=cat_indices, free_raw_data=True)
    del X_pos, y_pos
    gc.collect()
    reg_params: dict[str, Any] = {
        "objective": "gamma",  # strictly positive continuous-ish demand magnitude
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "max_bin": 63,
        "force_col_wise": True,
        "num_threads": num_threads,
        "seed": seed + 1,
        "verbose": -1,
    }
    bst_reg = lgb.train(reg_params, d_reg, num_boost_round=num_boost_round_reg)
    del d_reg
    gc.collect()
    cond_qty = np.maximum(bst_reg.predict(X_eval), 0.0).astype(np.float32)
    del bst_reg
    gc.collect()

    expected = np.maximum(prob_pos * cond_qty, 0.0).astype(np.float32)
    return {
        "prob_pos": prob_pos,
        "cond_qty": cond_qty,
        "expected": expected,
        "train_pos_rows": int(np.sum(pos_mask)),
        "train_total_rows": int(len(y_tr)),
    }
