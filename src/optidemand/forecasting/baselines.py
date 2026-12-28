"""Strictly causal statistical & intermittent-demand forecasting baselines (vectorized NumPy)."""

from __future__ import annotations

import numpy as np


def last_value_naive(sales_hist: np.ndarray, horizon: int = 28) -> np.ndarray:
    """Repeat the last observed sales at `origin_d` across the forecast horizon."""
    last = np.maximum(sales_hist[:, -1:], 0.0)
    return np.repeat(last, horizon, axis=1).astype(np.float32)


def seasonal_naive_7(sales_hist: np.ndarray, horizon: int = 28) -> np.ndarray:
    """Repeat the most recent matching weekday from the last 7 days ending at `origin_d`."""
    if sales_hist.shape[1] < 7:
        return last_value_naive(sales_hist, horizon)
    week = np.maximum(sales_hist[:, -7:], 0.0)
    idx = np.arange(horizon) % 7
    return week[:, idx].astype(np.float32)


def moving_average(
    sales_hist: np.ndarray,
    active_mask_hist: np.ndarray | None = None,
    window: int = 28,
    horizon: int = 28,
) -> np.ndarray:
    """Trailing active-day moving average ending at `origin_d`."""
    tail = np.maximum(sales_hist[:, -window:], 0.0)
    if active_mask_hist is not None:
        m = active_mask_hist[:, -window:]
        denom = np.sum(m, axis=1, keepdims=True)
        num = np.sum(np.where(m, tail, 0.0), axis=1, keepdims=True)
        mean = np.where(denom > 0, num / np.maximum(denom, 1), 0.0)
    else:
        mean = np.mean(tail, axis=1, keepdims=True)
    return np.repeat(mean, horizon, axis=1).astype(np.float32)


def simple_exponential_smoothing(
    sales_hist: np.ndarray,
    active_mask_hist: np.ndarray | None = None,
    alpha: float = 0.15,
    horizon: int = 28,
    lookback: int = 365,
) -> np.ndarray:
    """Vectorized SES (statistical baseline) across all series strictly up to `origin_d`."""
    y = np.maximum(sales_hist[:, -lookback:].astype(np.float64), 0.0)
    m = (
        active_mask_hist[:, -lookback:]
        if active_mask_hist is not None
        else np.ones_like(y, dtype=bool)
    )
    n, t_len = y.shape
    level = np.zeros(n, dtype=np.float64)
    init = np.zeros(n, dtype=bool)
    for t in range(t_len):
        valid = m[:, t]
        first = valid & (~init)
        level[first] = y[first, t]
        init[first] = True
        upd = valid & init & (~first)
        level[upd] = alpha * y[upd, t] + (1.0 - alpha) * level[upd]
    return np.repeat(np.maximum(level, 0.0)[:, None], horizon, axis=1).astype(np.float32)


def croston_family(
    sales_hist: np.ndarray,
    active_mask_hist: np.ndarray | None = None,
    variant: str = "sba",
    alpha: float = 0.10,
    horizon: int = 28,
    lookback: int = 540,
) -> np.ndarray:
    """Vectorized Croston ('classic') and Syntetos-Boylan Approximation ('sba') intermittent baselines."""
    if variant not in ("classic", "sba"):
        raise ValueError(f"Unknown Croston variant: {variant}")
    y = np.maximum(sales_hist[:, -lookback:].astype(np.float64), 0.0)
    m = (
        active_mask_hist[:, -lookback:]
        if active_mask_hist is not None
        else np.ones_like(y, dtype=bool)
    )
    n, t_len = y.shape
    z = np.zeros(n, dtype=np.float64)
    p = np.ones(n, dtype=np.float64)
    q = np.zeros(n, dtype=np.float64)
    initialized = np.zeros(n, dtype=bool)

    for t in range(t_len):
        active = m[:, t]
        q[active] += 1.0
        pos = active & (y[:, t] > 0.0)
        first = pos & (~initialized)
        if np.any(first):
            z[first] = y[first, t]
            p[first] = np.maximum(q[first], 1.0)
            q[first] = 0.0
            initialized[first] = True
        upd = pos & initialized & (~first)
        if np.any(upd):
            z[upd] = alpha * y[upd, t] + (1.0 - alpha) * z[upd]
            p[upd] = alpha * q[upd] + (1.0 - alpha) * p[upd]
            q[upd] = 0.0

    factor = (1.0 - alpha / 2.0) if variant == "sba" else 1.0
    rate = np.where(initialized & (p > 0.0), factor * z / np.maximum(p, 1e-6), 0.0)
    return np.repeat(np.maximum(rate, 0.0)[:, None], horizon, axis=1).astype(np.float32)


def tsb_intermittent(
    sales_hist: np.ndarray,
    active_mask_hist: np.ndarray | None = None,
    alpha_d: float = 0.10,
    alpha_p: float = 0.08,
    horizon: int = 28,
    lookback: int = 540,
) -> np.ndarray:
    """Vectorized Teunter-Syntetos-Babai (TSB) baseline — handles obsolescence & long zero streaks."""
    y = np.maximum(sales_hist[:, -lookback:].astype(np.float64), 0.0)
    m = (
        active_mask_hist[:, -lookback:]
        if active_mask_hist is not None
        else np.ones_like(y, dtype=bool)
    )
    n, t_len = y.shape
    z = np.zeros(n, dtype=np.float64)
    prob = np.zeros(n, dtype=np.float64)
    initialized = np.zeros(n, dtype=bool)

    for t in range(t_len):
        active = m[:, t]
        pos = active & (y[:, t] > 0.0)
        first = pos & (~initialized)
        if np.any(first):
            z[first] = y[first, t]
            prob[first] = 1.0
            initialized[first] = True
        upd_pos = pos & initialized & (~first)
        if np.any(upd_pos):
            z[upd_pos] = alpha_d * y[upd_pos, t] + (1.0 - alpha_d) * z[upd_pos]
            prob[upd_pos] = alpha_p * 1.0 + (1.0 - alpha_p) * prob[upd_pos]
        upd_zero = active & (~pos) & initialized
        if np.any(upd_zero):
            prob[upd_zero] = (1.0 - alpha_p) * prob[upd_zero]

    rate = np.where(initialized, prob * z, 0.0)
    return np.repeat(np.maximum(rate, 0.0)[:, None], horizon, axis=1).astype(np.float32)


def cold_start_dept_prior(
    sales_hist: np.ndarray,
    active_mask_hist: np.ndarray,
    group_codes: np.ndarray,
    window: int = 28,
    horizon: int = 28,
) -> np.ndarray:
    """Store×Dept historical trailing mean prior (fallback for cold-start SKUs with < 7 active days)."""
    tail_s = sales_hist[:, -window:]
    tail_m = active_mask_hist[:, -window:]
    n_groups = int(np.max(group_codes)) + 1
    out_rate = np.zeros(len(group_codes), dtype=np.float32)
    global_mean = float(np.mean(tail_s[tail_m])) if np.any(tail_m) else 0.0
    for g in range(n_groups):
        sel = group_codes == g
        gm = tail_m[sel]
        gs = tail_s[sel]
        val = float(np.mean(gs[gm])) if np.any(gm) else global_mean
        out_rate[sel] = max(val, 0.0)
    return np.repeat(out_rate[:, None], horizon, axis=1)


BASELINE_REGISTRY = (
    "last_value_naive",
    "seasonal_naive_7",
    "moving_average_28",
    "ses_alpha015",
    "croston_classic",
    "croston_sba",
    "tsb_intermittent",
)


def predict_baseline(
    name: str,
    sales_hist: np.ndarray,
    active_mask_hist: np.ndarray | None = None,
    horizon: int = 28,
) -> np.ndarray:
    if name == "last_value_naive":
        return last_value_naive(sales_hist, horizon=horizon)
    if name == "seasonal_naive_7":
        return seasonal_naive_7(sales_hist, horizon=horizon)
    if name == "moving_average_28":
        return moving_average(sales_hist, active_mask_hist, window=28, horizon=horizon)
    if name == "ses_alpha015":
        return simple_exponential_smoothing(sales_hist, active_mask_hist, alpha=0.15, horizon=horizon)
    if name == "croston_classic":
        return croston_family(sales_hist, active_mask_hist, variant="classic", alpha=0.10, horizon=horizon)
    if name == "croston_sba":
        return croston_family(sales_hist, active_mask_hist, variant="sba", alpha=0.10, horizon=horizon)
    if name == "tsb_intermittent":
        return tsb_intermittent(sales_hist, active_mask_hist, alpha_d=0.10, alpha_p=0.08, horizon=horizon)
    raise ValueError(f"Unknown baseline: {name}")
