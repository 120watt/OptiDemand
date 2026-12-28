"""Forecasting evaluation metrics, probabilistic metrics, and official M5 12-level WRMSSE."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import polars as pl


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    denom = float(np.sum(np.abs(y_true)))
    if denom == 0.0:
        return None
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean signed error: positive = over-forecast, negative = under-forecast."""
    return float(np.mean(y_pred - y_true))


def pct_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    denom = float(np.sum(np.abs(y_true)))
    if denom == 0.0:
        return None
    return float(np.sum(y_pred - y_true) / denom)


def pinball_loss(y_true: np.ndarray, y_pred_q: np.ndarray, q: float) -> float:
    err = y_true - y_pred_q
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(np.maximum(upper - lower, 0.0)))


def interval_score(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float = 0.20) -> float:
    """Winkler / proper interval score for a central (1 - alpha) interval (lower is better)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    width = np.maximum(hi - lo, 0.0)
    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    return float(np.mean(width + (2.0 / alpha) * below + (2.0 / alpha) * above))


def brier_score(y_binary: np.ndarray, prob: np.ndarray) -> float:
    y = np.asarray(y_binary, dtype=np.float64)
    p = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def binary_log_loss(y_binary: np.ndarray, prob: np.ndarray, eps: float = 1e-7) -> float:
    y = np.asarray(y_binary, dtype=np.float64)
    p = np.clip(np.asarray(prob, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def quantile_crossing_rate(q_matrix: np.ndarray) -> float:
    """Fraction of rows where any adjacent quantile pair violates monotonicity q_k <= q_{k+1}.

    `q_matrix` has shape (N, K) ordered by ascending quantile level.
    """
    if q_matrix.shape[1] < 2:
        return 0.0
    violations = np.any(np.diff(q_matrix, axis=1) < -1e-9, axis=1)
    return float(np.mean(violations))


def enforce_non_negative_monotonic_quantiles(q_matrix: np.ndarray) -> np.ndarray:
    """Clip to >= 0 and sort ascending across quantile axis to repair crossings."""
    return np.sort(np.maximum(q_matrix, 0.0), axis=1)


def compute_point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    w = wmape(y_t, y_p)
    pb = pct_bias(y_t, y_p)
    return {
        "n": int(len(y_t)),
        "actual_sum": round(float(np.sum(y_t)), 2),
        "pred_sum": round(float(np.sum(y_p)), 2),
        "mae": round(mae(y_t, y_p), 5),
        "rmse": round(rmse(y_t, y_p), 5),
        "wmape": round(w, 5) if w is not None else None,
        "bias": round(bias(y_t, y_p), 5),
        "pct_bias": round(pb, 5) if pb is not None else None,
    }


def compute_series_rmsse_scales(sales_wide_train: np.ndarray) -> np.ndarray:
    """Compute M5 RMSSE denominator (mean squared 1-day naive diff) per series strictly over training.

    Per official M5 specification, leading zeros BEFORE each series' first non-zero sale
    are excluded from the scale denominator. Series with < 2 observations after first
    sale or zero variance receive `np.nan` and are handled transparently.
    """
    n_series, _ = sales_wide_train.shape
    scales = np.full(n_series, np.nan, dtype=np.float64)
    for i in range(n_series):
        row = sales_wide_train[i]
        nz = np.flatnonzero(row > 0)
        if nz.size == 0:
            continue
        active = row[nz[0] :]
        if active.size < 2:
            continue
        diffs = np.diff(active)
        s = float(np.mean(diffs * diffs))
        if s > 0.0:
            scales[i] = s
    return scales


# Official M5 12 aggregation levels (total = 42,840 series for full M5)
M5_HIERARCHY_LEVELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("L1_Total", ()),
    ("L2_State", ("state_id",)),
    ("L3_Store", ("store_id",)),
    ("L4_Category", ("cat_id",)),
    ("L5_Department", ("dept_id",)),
    ("L6_State_Cat", ("state_id", "cat_id")),
    ("L7_State_Dept", ("state_id", "dept_id")),
    ("L8_Store_Cat", ("store_id", "cat_id")),
    ("L9_Store_Dept", ("store_id", "dept_id")),
    ("L10_Item", ("item_id",)),
    ("L11_State_Item", ("state_id", "item_id")),
    ("L12_Store_Item", ("store_id", "item_id")),
)


class M5HierarchicalEvaluator:
    """Exact official M5 12-level WRMSSE evaluator using strictly origin-time scales and weights.

    Given:
      - `meta_df`: DataFrame of length N (e.g. 30,490) with columns:
        `store_id, state_id, cat_id, dept_id, item_id`.
      - `sales_hist`: float64 array (N, T_train) strictly ending at `origin_d`.
      - `revenue_last28`: float64 array (N,) of dollar sales summed strictly over
        `[origin_d - 27, origin_d]` (zero future/holdout information!).
    """

    def __init__(
        self,
        meta_df: pd.DataFrame,
        sales_hist: np.ndarray,
        revenue_last28: np.ndarray,
    ) -> None:
        self.meta_df = meta_df.reset_index(drop=True)
        self.n_series = len(self.meta_df)
        assert sales_hist.shape[0] == self.n_series
        assert revenue_last28.shape == (self.n_series,)

        self.level_info: list[dict[str, Any]] = []
        total_rev = float(np.sum(revenue_last28))
        assert total_rev > 0.0, "Origin revenue over last 28 days must be positive for WRMSSE weights."

        for level_name, group_cols in M5_HIERARCHY_LEVELS:
            if not group_cols:
                group_ids = np.zeros(self.n_series, dtype=np.int32)
                n_groups = 1
            else:
                codes, uniques = pd.factorize(
                    self.meta_df[list(group_cols)].astype(str).agg("|".join, axis=1),
                    sort=True,
                )
                group_ids = codes.astype(np.int32)
                n_groups = len(uniques)

            # Aggregate history (n_groups, T_train) via fast bincount/matrix-free add.at
            agg_hist = np.zeros((n_groups, sales_hist.shape[1]), dtype=np.float64)
            np.add.at(agg_hist, group_ids, sales_hist)
            scales = compute_series_rmsse_scales(agg_hist)

            agg_rev = np.bincount(group_ids, weights=revenue_last28, minlength=n_groups).astype(np.float64)
            weights = agg_rev / float(np.sum(agg_rev))
            valid = np.isfinite(scales) & (scales > 0.0)
            if np.any(valid):
                w_norm = np.where(valid, weights, 0.0)
                w_sum = float(np.sum(w_norm))
                if w_sum > 0:
                    w_norm = w_norm / w_sum
            else:
                w_norm = np.zeros(n_groups, dtype=np.float64)

            self.level_info.append(
                {
                    "name": level_name,
                    "group_ids": group_ids,
                    "n_groups": n_groups,
                    "scales": scales,
                    "weights": w_norm,
                    "raw_weights_sum": float(np.sum(weights)),
                    "skipped_series": int(np.sum(~valid)),
                    "valid_mask": valid,
                }
            )

    def score(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
        """Score a bottom-level forecast (N, H) using exact coherent bottom-up aggregation."""
        assert y_true.shape == y_pred.shape and y_true.shape[0] == self.n_series
        per_level: dict[str, dict[str, Any]] = {}
        wrmsse_values: list[float] = []
        max_coherence_err = 0.0
        bottom_sum_pred = np.sum(y_pred, axis=0)

        for info in self.level_info:
            n_g = info["n_groups"]
            g_ids = info["group_ids"]
            agg_true = np.zeros((n_g, y_true.shape[1]), dtype=np.float64)
            agg_pred = np.zeros((n_g, y_pred.shape[1]), dtype=np.float64)
            np.add.at(agg_true, g_ids, y_true)
            np.add.at(agg_pred, g_ids, y_pred)

            coherence_err = float(np.max(np.abs(np.sum(agg_pred, axis=0) - bottom_sum_pred)))
            max_coherence_err = max(max_coherence_err, coherence_err)

            mse = np.mean((agg_true - agg_pred) ** 2, axis=1)
            valid = info["valid_mask"]
            has_valid_weight = bool(np.any(valid & (info["weights"] > 0.0)))
            rmsse_arr = np.zeros(n_g, dtype=np.float64)
            rmsse_arr[valid] = np.sqrt(mse[valid] / info["scales"][valid])
            lvl_wrmsse = float(np.sum(info["weights"][valid] * rmsse_arr[valid])) if has_valid_weight else None
            if lvl_wrmsse is not None:
                wrmsse_values.append(lvl_wrmsse)
            lvl_wmape = wmape(agg_true.ravel(), agg_pred.ravel())
            per_level[info["name"]] = {
                "n_series": n_g,
                "skipped_zero_scale": info["skipped_series"],
                "wrmsse": round(lvl_wrmsse, 6) if lvl_wrmsse is not None else None,
                "wmape": round(lvl_wmape, 5) if lvl_wmape is not None else None,
                "mae": round(mae(agg_true.ravel(), agg_pred.ravel()), 5),
            }

        overall_wrmsse = float(np.mean(wrmsse_values)) if wrmsse_values else None
        return {
            "wrmsse": round(overall_wrmsse, 6) if overall_wrmsse is not None else None,
            "bottom_rmsse_weighted": per_level["L12_Store_Item"]["wrmsse"],
            "valid_levels_count": len(wrmsse_values),
            "total_series_across_12_levels": sum(i["n_groups"] for i in self.level_info),
            "max_coherence_error": round(max_coherence_err, 12),
            "levels": per_level,
        }


def compute_bottom_series_rmsse(
    sales_hist: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """Per-series RMSSE vector (length N), NaN where training scale is undefined."""
    scales = compute_series_rmsse_scales(sales_hist)
    mse = np.mean((y_true - y_pred) ** 2, axis=1)
    out = np.full(len(scales), np.nan, dtype=np.float64)
    valid = np.isfinite(scales) & (scales > 0.0)
    out[valid] = np.sqrt(mse[valid] / scales[valid])
    return out


def compute_demand_regimes_origin(
    sales_hist: np.ndarray,
    active_mask_hist: np.ndarray,
) -> np.ndarray:
    """Classify each series into Syntetos-Boylan regime strictly from history <= origin_d."""
    n = sales_hist.shape[0]
    labels = np.empty(n, dtype=object)
    for i in range(n):
        act = sales_hist[i, active_mask_hist[i]]
        if act.size < 7:
            labels[i] = "ColdStart"
            continue
        nz = act[act > 0]
        if nz.size == 0:
            labels[i] = "NoSales"
            continue
        adi = act.size / nz.size
        mean_nz = float(np.mean(nz))
        std_nz = float(np.std(nz, ddof=1)) if nz.size > 1 else 0.0
        cv2 = (std_nz / mean_nz) ** 2 if mean_nz > 0 else 0.0
        if adi < 1.32 and cv2 < 0.49:
            labels[i] = "Smooth"
        elif adi < 1.32:
            labels[i] = "Erratic"
        elif cv2 < 0.49:
            labels[i] = "Intermittent"
        else:
            labels[i] = "Lumpy"
    return labels


def load_store_meta_and_wide(
    cfg_sales_dir: Any,
    dim_items_path: Any,
    dim_stores_path: Any,
    max_d_num: int,
    store_ids: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load compact wide float32 matrices `(sales, prices, active_mask)` ordered by `(store_idx, item_idx, d_num)`."""
    items = pl.read_parquet(dim_items_path)
    stores = pl.read_parquet(dim_stores_path)
    if store_ids is not None:
        stores = stores.filter(pl.col("store_id").is_in(store_ids)).sort("store_idx")
    else:
        stores = stores.sort("store_idx")

    n_items = items.height
    store_list = stores["store_id"].to_list()
    n_total = len(store_list) * n_items
    sales_wide = np.empty((n_total, max_d_num), dtype=np.float32)
    price_wide = np.full((n_total, max_d_num), np.nan, dtype=np.float32)
    active_wide = np.zeros((n_total, max_d_num), dtype=bool)
    meta_parts: list[pd.DataFrame] = []

    items_pd = items.sort("item_idx").to_pandas()
    stores_pd = stores.to_pandas().set_index("store_id")

    for s_pos, sid in enumerate(store_list):
        pq_path = cfg_sales_dir / f"store_id={sid}" / "data.parquet"
        df = (
            pl.scan_parquet(pq_path)
            .filter(pl.col("d_num") <= max_d_num)
            .select(["item_idx", "d_num", "sales", "sell_price", "is_pre_launch_price"])
            .sort(["item_idx", "d_num"])
            .collect()
        )
        assert df.height == n_items * max_d_num, f"Unexpected shape in {sid}: {df.height}"
        lo = s_pos * n_items
        hi = lo + n_items
        sales_wide[lo:hi] = df["sales"].to_numpy().reshape(n_items, max_d_num).astype(np.float32)
        price_wide[lo:hi] = df["sell_price"].to_numpy().reshape(n_items, max_d_num).astype(np.float32)
        active_wide[lo:hi] = (~df["is_pre_launch_price"].to_numpy().reshape(n_items, max_d_num))

        part = items_pd[["item_idx", "item_id", "dept_id", "cat_id"]].copy()
        part["store_id"] = sid
        part["store_idx"] = int(stores_pd.loc[sid, "store_idx"])
        part["state_id"] = str(stores_pd.loc[sid, "state_id"])
        meta_parts.append(part)

    meta_df = pd.concat(meta_parts, ignore_index=True)
    return meta_df, sales_wide, price_wide, active_wide
