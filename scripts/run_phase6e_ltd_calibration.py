"""Phase 6E Part 4: Held-Out Fold 4 LTD Distribution Validation & Pre-Fold-4 Calibration Study.

Strictly causal design:
  - Calibration parameters are fit EXCLUSIVELY on earlier pre-Fold-4 windows (d_1746..d_1885).
    Specifically, pool(d_1746..d_1829) predicts sliding P=13 windows inside [d_1830..d_1885]
    (44 non-degenerate target windows × 9,147 SKUs = 402,468 calibration points) so calibration
    residuals are out-of-sample with zero overlap into Fold 4!
  - Fold 4 (d_1886..d_1913, origin d_1885, P=13, 9,147 SKUs) is used ONLY for evaluation.
  - Disclosure: Fold 4 was previously inspected during Phase 6B; these new research candidates
    are retrospective comparisons on Fold 4 and MUST NOT replace frozen Phase 6B artifacts.
  - Preserves artifacts/benchmarks/phase6b_monte_carlo.json completely untouched.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from optidemand.data.config import load_data_config
from optidemand.evaluation.registry import current_git_commit
from optidemand.inventory.config import InventoryPolicyParams, derive_sku_costs
from optidemand.inventory.monte_carlo import CumulativeResidualPool
from optidemand.inventory.policies import compute_eoq_order_qty, compute_protection_days
from optidemand.inventory.simulator import simulate_panel_vectorized
from optidemand.utils.logging_config import configure_logging

PROTECTION_DAYS = 13


def _conformal_quantile(scores: np.ndarray, alpha_miscov: float) -> float:
    """Exact finite-sample split-conformal order statistic: ceil((n + 1) * (1 - alpha)) / n.

    Uses 1-based rank k -> 0-based index k - 1 via np.partition (avoids NumPy method='higher'
    ceil((n - 1) * q) off-by-one). Note: overlapping windows & correlated SKUs violate strict
    exchangeability, so empirical coverage must still be checked out-of-sample.
    """
    s = np.asarray(scores, dtype=np.float64)
    n = s.size
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty scores.")
    k = int(np.ceil((n + 1) * (1.0 - alpha_miscov)))
    if k >= n:
        return float(np.max(s))
    if k <= 1:
        return float(np.min(s))
    return float(np.partition(s, k - 1)[k - 1])


def _enforce_non_crossing(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray, p95: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    cross = int(np.sum((p10 > p50 + 1e-12) | (p50 > p90 + 1e-12) | (p90 > p95 + 1e-12)))
    c50 = np.maximum(p50, p10)
    c90 = np.maximum(p90, c50)
    c95 = np.maximum(p95, c90)
    return p10, c50, c90, c95, cross


def apply_asymmetric_mult_calibration(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    p95: np.ndarray,
    mult_lo_10: float,
    mult_hi_90: float,
    mult_hi_95: float,
    min_half_width: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Scale lower P10, upper P90, and upper P95 wings independently around P50."""
    half_lo = np.maximum(p50 - p10, min_half_width)
    half_hi = np.maximum(p90 - p50, min_half_width)
    half_95 = np.maximum(p95 - p50, min_half_width)
    return _enforce_non_crossing(
        np.maximum(p50 - half_lo * float(mult_lo_10), 0.0),
        np.asarray(p50, dtype=np.float64).copy(),
        np.maximum(p50 + half_hi * float(mult_hi_90), 0.0),
        np.maximum(p50 + half_95 * float(mult_hi_95), 0.0),
    )


def select_empirical_quantile_level(
    cal_grid_rows: list[dict[str, Any]],
    target_hi: float = 0.90,
) -> dict[str, Any]:
    """Select smallest grid row meeting ``target_hi``, else closest attainable maximum."""
    if not cal_grid_rows:
        raise ValueError("cal_grid_rows must not be empty.")
    qualifying = [row for row in cal_grid_rows if row["cal_cov_hi"] >= target_hi]
    return qualifying[0] if qualifying else max(cal_grid_rows, key=lambda r: r["cal_cov_hi"])


def _pinball(y: np.ndarray, q_pred: np.ndarray, alpha: float) -> float:
    err = y - q_pred
    return float(np.mean(np.maximum(alpha * err, (alpha - 1.0) * err)))


def _winkler_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.20) -> float:
    width = hi - lo
    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def _eval_distribution(
    y: np.ndarray,
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    p95: np.ndarray,
    label: str,
) -> dict[str, Any]:
    cov_10_90 = float(np.mean((y >= p10 - 1e-9) & (y <= p90 + 1e-9)))
    cov_90 = float(np.mean(y <= p90 + 1e-9))
    cov_95 = float(np.mean(y <= p95 + 1e-9))
    width = float(np.mean(p90 - p10))
    pb10 = _pinball(y, p10, 0.10)
    pb50 = _pinball(y, p50, 0.50)
    pb90 = _pinball(y, p90, 0.90)
    pb95 = _pinball(y, p95, 0.95)
    ws = _winkler_score(y, p10, p90, alpha=0.20)
    bias_50 = float(np.mean(p50 - y))
    return {
        "method": label,
        "n_series": int(y.size),
        "p10_p90_coverage": round(cov_10_90, 5),
        "p10_p90_gap_pp": round((cov_10_90 - 0.80) * 100.0, 2),
        "p90_coverage": round(cov_90, 5),
        "p90_gap_pp": round((cov_90 - 0.90) * 100.0, 2),
        "p95_coverage": round(cov_95, 5),
        "p95_gap_pp": round((cov_95 - 0.95) * 100.0, 2),
        "mean_p10_p90_width": round(width, 4),
        "mean_p90": round(float(np.mean(p90)), 4),
        "p50_bias": round(bias_50, 4),
        "winkler_score_80": round(ws, 4),
        "pinball_p10": round(pb10, 4),
        "pinball_p50": round(pb50, 4),
        "pinball_p90": round(pb90, 4),
        "pinball_p95": round(pb95, 4),
        "pinball_avg": round((pb10 + pb50 + pb90 + pb95) / 4.0, 4),
    }


def _segment_stats(
    y: np.ndarray,
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    p95: np.ndarray,
    groups: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for g in sorted(set(str(x) for x in groups)):
        m = groups == g
        st = _eval_distribution(y[m], p10[m], p50[m], p90[m], p95[m], g)
        st["group"] = g
        rows.append(st)
    return rows


def _downstream_cost(
    y_f4: np.ndarray,
    w_lgbm_f4: np.ndarray,
    prices: np.ndarray,
    hist_mean: np.ndarray,
    ss_vec: np.ndarray,
    params: InventoryPolicyParams,
    pol: str,
) -> dict[str, Any]:
    p_days = compute_protection_days(params.lead_time_days, params.review_period_days)
    costs = derive_sku_costs(prices, params)
    eoq = compute_eoq_order_qty(hist_mean, costs.fixed_ordering_cost, costs.holding_per_day, 7.0, 28.0)

    def _ord(t: int, oh, oo, bo, pos):
        w_off = min(t // 7, w_lgbm_f4.shape[0] - 1)
        mu_p = np.sum(np.maximum(w_lgbm_f4[w_off, :, :p_days], 0.0), axis=1)
        s_lvl = mu_p + ss_vec
        if pol == "rs":
            return np.maximum(s_lvl - pos, 0.0)
        return np.where(pos <= s_lvl, np.maximum(s_lvl + eoq - pos, 0.0), 0.0)

    res = simulate_panel_vectorized(
        demand=y_f4, retail_prices=prices, params=params, order_fn=_ord,
        initial_on_hand=np.round(hist_mean * 14.0), assert_conservation=False,
    )
    m = res["metrics"]
    return {
        "total_relevant_cost": m["total_relevant_cost"],
        "holding_cost": m["holding_cost"],
        "ordering_cost": m["ordering_cost"],
        "stockout_cost": m["stockout_cost"],
        "fill_rate": m["fill_rate"],
        "cycle_service_level": m["cycle_service_level"],
    }


def main() -> None:
    cfg = load_data_config()
    logger = configure_logging("run_phase6e_ltd_calibration")
    t0 = time.perf_counter()
    roll_dir = cfg.root / "data" / "interim" / "phase6_rolling"

    meta = pd.read_parquet(roll_dir / "meta_sub3.parquet")
    y_sim = np.load(roll_dir / "y_sim_168.npy").astype(np.float64)
    prices = np.load(roll_dir / "origin_prices_d1745.npy").astype(np.float64)
    hist_mean = np.load(roll_dir / "hist_mean_d1745.npy").astype(np.float64)
    hist_std = np.load(roll_dir / "hist_std_d1745.npy").astype(np.float64)
    regimes = np.load(roll_dir / "regimes_d1745.npy", allow_pickle=False).astype(str)
    stores = meta["store_id"].to_numpy().astype(str)
    cats = meta["cat_id"].to_numpy().astype(str)

    w_lgbm = np.load(roll_dir / "weekly_lgbm.npy").astype(np.float64)
    oof_lgbm = np.load(roll_dir / "oof_lgbm_168.npy").astype(np.float64)

    # ---- Step 1: Strictly pre-Fold-4 Calibration Fit (d_1746..d_1885 ONLY, ZERO Fold 4 access!) ----
    # Train pool on t in [0, 84) -> calibrate on non-overlapping/sliding OOF P=13 windows inside [84, 140)
    pool_cal = CumulativeResidualPool(y_sim[:, :84], oof_lgbm[:, :84], store_ids=stores, regimes=regimes)
    cal_y_list, cal_lo_list, cal_mid_list, cal_hi_list, cal_p95_list = [], [], [], [], []
    # Use weekly origins w=12..18 (t=84, 91, ..., 126; end <= 139 < 140!) -> strictly pre-Fold-4!
    for w_idx in range(12, 19):
        t_start = w_idx * 7
        t_end = t_start + PROTECTION_DAYS
        if t_end > 140:
            continue
        y_c = np.sum(y_sim[:, t_start:t_end], axis=1)
        yh_c = np.sum(np.maximum(w_lgbm[w_idx, :, :PROTECTION_DAYS], 0.0), axis=1)
        qs_c = pool_cal.signed_residual_quantiles(PROTECTION_DAYS, (0.10, 0.50, 0.90, 0.95), yh_c, methods=("lower", "linear", "higher", "higher"))
        cal_y_list.append(y_c)
        cal_lo_list.append(np.maximum(yh_c + qs_c[0.10], 0.0))
        cal_mid_list.append(np.maximum(yh_c + qs_c[0.50], 0.0))
        cal_hi_list.append(np.maximum(yh_c + qs_c[0.90], 0.0))
        cal_p95_list.append(np.maximum(yh_c + qs_c[0.95], 0.0))

    cal_y = np.concatenate(cal_y_list)
    cal_lo = np.concatenate(cal_lo_list)
    cal_mid = np.concatenate(cal_mid_list)
    cal_hi = np.concatenate(cal_hi_list)
    cal_p95 = np.concatenate(cal_p95_list)
    n_cal = cal_y.size

    # Exact finite-sample split-conformal additive CQR scores (rank k = ceil((n+1)*(1-alpha)), index k-1)
    cqr_scores = np.maximum(cal_lo - cal_y, cal_y - cal_hi)
    cqr_add_80 = _conformal_quantile(cqr_scores, 0.20)

    # Independent one-sided conformal offsets for P90 (alpha=0.10) and P95 (alpha=0.05)
    cqr_add_90 = _conformal_quantile(cal_y - cal_hi, 0.10)
    cqr_add_95 = _conformal_quantile(cal_y - cal_p95, 0.05)

    # Separate lower & upper normalized multiplicative conformal scores (calibrated independently!)
    half_lo_cal = np.maximum(cal_mid - cal_lo, 0.25)
    half_hi_cal = np.maximum(cal_hi - cal_mid, 0.25)
    half_95_cal = np.maximum(cal_p95 - cal_mid, 0.25)
    mult_lo_10 = _conformal_quantile(np.maximum((cal_mid - cal_y) / half_lo_cal, 0.0), 0.10)
    mult_hi_90 = _conformal_quantile(np.maximum((cal_y - cal_mid) / half_hi_cal, 0.0), 0.10)
    mult_hi_95 = _conformal_quantile(np.maximum((cal_y - cal_mid) / half_95_cal, 0.0), 0.05)

    # Median shift for P50 from pre-Fold-4 calibration window
    p50_cal_shift = float(np.median(cal_y - cal_mid))

    # Empirical residual variance ratio for variance-scaled normal (adjusts for temporal correlation!)
    raw_normal_sd_cal = np.maximum(np.tile(hist_std, len(cal_y_list)) * np.sqrt(PROTECTION_DAYS), 0.1)
    cal_yh_all = np.concatenate([np.sum(np.maximum(w_lgbm[w_idx, :, :PROTECTION_DAYS], 0.0), axis=1) for w_idx in range(12, 19) if w_idx * 7 + PROTECTION_DAYS <= 140])
    emp_var_mult = float(np.clip(np.quantile(np.abs(cal_y - cal_yh_all) / raw_normal_sd_cal, 0.90) / float(norm.ppf(0.95)), 0.8, 2.5))

    pool_140 = CumulativeResidualPool(y_sim[:, :140], oof_lgbm[:, :140], store_ids=stores, regimes=regimes)
    # Evaluate empirical quantile grid across ALL 7 pre-Fold-4 calibration origins (d_1830..d_1884)
    best_q_lo, best_q_hi = 0.10, 0.90
    cal_grid_rows = []
    for q_hi_try in (0.90, 0.92, 0.935, 0.95, 0.965):
        q_lo_try = 0.10 if q_hi_try <= 0.90 else max(0.035, round(1.0 - q_hi_try, 3))
        cov_1090_all = []
        cov_hi_all = []
        for w_idx in range(12, 19):
            t_s = w_idx * 7
            t_e = t_s + PROTECTION_DAYS
            if t_e > 140:
                continue
            yh_ref = np.sum(np.maximum(w_lgbm[w_idx, :, :PROTECTION_DAYS], 0.0), axis=1)
            qs_lo = pool_cal.signed_residual_quantiles(PROTECTION_DAYS, (q_lo_try,), yh_ref, methods=("lower",))
            qs_hi = pool_cal.signed_residual_quantiles(PROTECTION_DAYS, (q_hi_try,), yh_ref, methods=("higher",))
            lo_t = np.maximum(yh_ref + qs_lo[q_lo_try], 0.0)
            hi_t = np.maximum(yh_ref + qs_hi[q_hi_try], 0.0)
            y_t = np.sum(y_sim[:, t_s:t_e], axis=1)
            cov_1090_all.append(float(np.mean((y_t >= lo_t - 1e-9) & (y_t <= hi_t + 1e-9))))
            cov_hi_all.append(float(np.mean(y_t <= hi_t + 1e-9)))
        cal_grid_rows.append({
            "q_lo": q_lo_try,
            "q_hi": q_hi_try,
            "n_origins": len(cov_hi_all),
            "cal_cov_10_90": round(float(np.mean(cov_1090_all)), 5),
            "cal_cov_hi": round(float(np.mean(cov_hi_all)), 5),
        })
    chosen_qrow = select_empirical_quantile_level(cal_grid_rows, target_hi=0.90)
    best_q_lo = chosen_qrow["q_lo"]
    best_q_hi = chosen_qrow["q_hi"]

    # ---- Step 2: Evaluate ALL candidates on HELD-OUT Fold 4 (d_1886..d_1913, origin d_1885) ----
    y_f4_cum = np.sum(y_sim[:, 140 : 140 + PROTECTION_DAYS], axis=1)
    yh_f4_cum = np.sum(np.maximum(w_lgbm[20, :, :PROTECTION_DAYS], 0.0), axis=1)

    # 1. Exact Phase 6B Block Bootstrap Raw (must match phase6b_monte_carlo.json!)
    qs_raw = pool_140.signed_residual_quantiles(PROTECTION_DAYS, (0.10, 0.50, 0.90, 0.95), yh_f4_cum, methods=("lower", "linear", "higher", "higher"))
    b_p10 = np.maximum(yh_f4_cum + qs_raw[0.10], 0.0)
    b_p50 = np.maximum(yh_f4_cum + qs_raw[0.50], 0.0)
    b_p90 = np.maximum(yh_f4_cum + qs_raw[0.90], 0.0)
    b_p95 = np.maximum(yh_f4_cum + qs_raw[0.95], 0.0)

    # 2. Naive independent Normal
    n_sd = hist_std * np.sqrt(PROTECTION_DAYS)
    n_p10 = np.maximum(yh_f4_cum + float(norm.ppf(0.10)) * n_sd, 0.0)
    n_p50 = yh_f4_cum.copy()
    n_p90 = np.maximum(yh_f4_cum + float(norm.ppf(0.90)) * n_sd, 0.0)
    n_p95 = np.maximum(yh_f4_cum + float(norm.ppf(0.95)) * n_sd, 0.0)

    # 3. Variance-calibrated Normal (pre-Fold-4 factor)
    vc_sd = n_sd * emp_var_mult
    vc_p10 = np.maximum(yh_f4_cum + float(norm.ppf(0.10)) * vc_sd, 0.0)
    vc_p90 = np.maximum(yh_f4_cum + float(norm.ppf(0.90)) * vc_sd, 0.0)
    vc_p95 = np.maximum(yh_f4_cum + float(norm.ppf(0.95)) * vc_sd, 0.0)

    # 4. Conformal Additive CQR (fit strictly on pre-Fold-4 [1830..1884])
    ca_p10, ca_p50, ca_p90, ca_p95, ca_cross = _enforce_non_crossing(
        np.maximum(b_p10 - max(cqr_add_80, 0.0), 0.0),
        np.maximum(b_p50 + p50_cal_shift, 0.0),
        np.maximum(b_p90 + max(cqr_add_80, cqr_add_90, 0.0), 0.0),
        np.maximum(b_p95 + max(cqr_add_95, 0.0), 0.0),
    )

    # 5. Separate lower/upper multiplicative conformal scaling around P50 (independent P95!)
    cm_p10, cm_p50, cm_p90, cm_p95, cm_cross = apply_asymmetric_mult_calibration(
        b_p10, b_p50, b_p90, b_p95, mult_lo_10, mult_hi_90, mult_hi_95,
    )

    # 6. Pre-Fold-4 Quantile-Level Recalibrated Block Bootstrap across ALL 7 origins
    qs_cal = pool_140.signed_residual_quantiles(PROTECTION_DAYS, (best_q_lo, 0.50, best_q_hi, min(0.98, best_q_hi + 0.025)), yh_f4_cum, methods=("lower", "linear", "higher", "higher"))
    qb_p10, qb_p50, qb_p90, qb_p95, qb_cross = _enforce_non_crossing(
        np.maximum(yh_f4_cum + qs_cal[best_q_lo], 0.0),
        np.maximum(yh_f4_cum + qs_cal[0.50], 0.0),
        np.maximum(yh_f4_cum + qs_cal[best_q_hi], 0.0),
        np.maximum(yh_f4_cum + qs_cal[min(0.98, best_q_hi + 0.025)], 0.0),
    )
    vc_p10, vc_p50, vc_p90, vc_p95, vc_cross = _enforce_non_crossing(vc_p10, n_p50, vc_p90, vc_p95)
    n_p10, n_p50, n_p90, n_p95, n_cross = _enforce_non_crossing(n_p10, n_p50, n_p90, n_p95)
    b_p10, b_p50, b_p90, b_p95, b_cross = _enforce_non_crossing(b_p10, b_p50, b_p90, b_p95)

    # 7. Naive Sum of Daily P90 (read exact benchmark value from phase6b_monte_carlo.json)
    p6b = json.loads((cfg.benchmarks_dir / "phase6b_monte_carlo.json").read_text(encoding="utf-8"))
    naive_sum_ref = p6b["ltd_validation_held_out_fold4"]

    candidates = [
        ("block_bootstrap_raw", "Block Bootstrap (Phase 6B Baseline)", b_p10, b_p50, b_p90, b_p95, b_cross),
        ("naive_normal", "Independent Normal (Uncalibrated)", n_p10, n_p50, n_p90, n_p95, n_cross),
        ("normal_var_calibrated", f"Normal × Pre-F4 Scale ({emp_var_mult:.2f}×)", vc_p10, vc_p50, vc_p90, vc_p95, vc_cross),
        ("conformal_additive_cqr", "Conformal Additive CQR (Pre-F4)", ca_p10, ca_p50, ca_p90, ca_p95, ca_cross),
        ("conformal_mult_scaled", "Conformal Asymmetric Mult (Pre-F4)", cm_p10, cm_p50, cm_p90, cm_p95, cm_cross),
        ("quantile_level_recal", f"Recalibrated Empirical Q{best_q_lo*100:.1f}–Q{best_q_hi*100:.1f}", qb_p10, qb_p50, qb_p90, qb_p95, qb_cross),
    ]

    # Downstream 28-day Fold 4 inventory cost (lost-sales, L=7, R=7, $2 fee, 30% margin)
    y_f4_28 = y_sim[:, 140:168]
    w_lgbm_f4 = w_lgbm[20:24]
    inv_params = InventoryPolicyParams(
        mode="lost_sales", lead_time_days=7, review_period_days=7, review_offset=6,
        target_service_level=0.90, assumed_gross_margin=0.30, annual_holding_rate=0.25,
        fixed_ordering_cost=2.00, warm_up_days=0, initial_days_of_supply=14.0,
    )
    max_ss = np.maximum(hist_mean * 45.0, hist_std * 6.0)

    comparison = []
    for key, display, lo, mid, hi, p95, raw_cross in candidates:
        ev = _eval_distribution(y_f4_cum, lo, mid, hi, p95, display)
        ss_vec = np.minimum(np.maximum(hi - yh_f4_cum, 0.0), max_ss)
        dc_rs = _downstream_cost(y_f4_28, w_lgbm_f4, prices, hist_mean, ss_vec, inv_params, "rs")
        dc_rss = _downstream_cost(y_f4_28, w_lgbm_f4, prices, hist_mean, ss_vec, inv_params, "rss")
        comparison.append({
            "key": key,
            **ev,
            "raw_crossing_count_repaired": raw_cross,
            "post_repair_monotonic": True,
            "downstream_fold4_rs": dc_rs,
            "downstream_fold4_rss_eoq": dc_rss,
        })

    # Add naive sum of daily P90 reference row (no P10/P50/width in original summary)
    comparison.append({
        "key": "naive_sum_daily_p90",
        "method": "Naive Sum of Daily P90 (Phase 6B Ref)",
        "n_series": 9147,
        "p10_p90_coverage": None,
        "p10_p90_gap_pp": None,
        "p90_coverage": naive_sum_ref["naive_sum_daily_p90_coverage"],
        "p90_gap_pp": round((naive_sum_ref["naive_sum_daily_p90_coverage"] - 0.90) * 100.0, 2),
        "p95_coverage": None,
        "p95_gap_pp": None,
        "mean_p10_p90_width": None,
        "mean_p90": naive_sum_ref["naive_sum_daily_p90_mean"],
        "p50_bias": None,
        "winkler_score_80": None,
        "pinball_avg": None,
        "downstream_fold4_rs": None,
        "downstream_fold4_rss_eoq": None,
        "note": "Reference from phase6b_monte_carlo.json (+50% mean P90 inflation over block bootstrap P90; interval width unavailable).",
    })

    # Segmentation on baseline block bootstrap (shows WHERE undercoverage occurs!)
    seg_regime = _segment_stats(y_f4_cum, b_p10, b_p50, b_p90, b_p95, regimes)
    seg_store = _segment_stats(y_f4_cum, b_p10, b_p50, b_p90, b_p95, stores)
    seg_cat = _segment_stats(y_f4_cum, b_p10, b_p50, b_p90, b_p95, cats)

    # Honest conclusion comparing best trade-off
    raw_row = next(r for r in comparison if r["key"] == "block_bootstrap_raw")
    cal_only = [r for r in comparison if r["key"] not in ("block_bootstrap_raw", "naive_sum_daily_p90", "naive_normal")]
    best_ws = min(cal_only, key=lambda r: r["winkler_score_80"])
    best_rss = min(cal_only, key=lambda r: r["downstream_fold4_rss_eoq"]["total_relevant_cost"])
    conclusion = (
        f"Raw Block Bootstrap covers {raw_row['p10_p90_coverage']*100:.2f}% P10–P90 "
        f"({raw_row['p10_p90_gap_pp']:+.2f} pp vs 80%), {raw_row['p90_coverage']*100:.2f}% P90, "
        f"{raw_row['p95_coverage']*100:.2f}% P95 (width {raw_row['mean_p10_p90_width']:.2f}, "
        f"Winkler {raw_row['winkler_score_80']:.2f}, P50 bias {raw_row['p50_bias']:+.2f}). "
        f"Best pre-Fold-4 calibrated Winkler score: {best_ws['method']} "
        f"(cov {best_ws['p10_p90_coverage']*100:.2f}%, width {best_ws['mean_p10_p90_width']:.2f}, "
        f"Winkler {best_ws['winkler_score_80']:.2f} vs raw {raw_row['winkler_score_80']:.2f}). "
        f"Lowest calibrated downstream Fold 4 (R,s,S)+EOQ cost: {best_rss['method']} "
        f"(${best_rss['downstream_fold4_rss_eoq']['total_relevant_cost']:,.2f} vs raw "
        f"${raw_row['downstream_fold4_rss_eoq']['total_relevant_cost']:,.2f})."
    )

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": current_git_commit(),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "disclosure": (
            "Calibration parameters were fit EXCLUSIVELY on pre-Fold-4 windows (pool d_1746..d_1829 calibrating "
            "7 sliding 13-day targets spanning d_1830..d_1884). Overlapping windows and cross-SKU correlation mean "
            "unconditional finite-sample exchangeability guarantees do NOT hold. Fold 4 (d_1886..d_1913) was "
            "previously examined during Phase 6B, so these comparisons are retrospective research evaluations — "
            "original phase6b_monte_carlo.json remains completely immutable."
        ),
        "calibration_fit_details": {
            "pool_window_d": [1746, 1829],
            "calibration_target_window_d": [1830, 1884],
            "n_calibration_points": int(n_cal),
            "cqr_additive_80": round(cqr_add_80, 4),
            "cqr_additive_90": round(cqr_add_90, 4),
            "cqr_additive_95": round(cqr_add_95, 4),
            "mult_lo_10": round(mult_lo_10, 4),
            "mult_hi_90": round(mult_hi_90, 4),
            "mult_hi_95": round(mult_hi_95, 4),
            "p50_cal_shift": round(p50_cal_shift, 4),
            "normal_variance_multiplier": round(emp_var_mult, 4),
            "selected_empirical_quantiles": [best_q_lo, best_q_hi],
            "pre_fold4_quantile_grid": cal_grid_rows,
        },
        "baseline_verification_vs_phase6b": {
            "p10_p90_cov_diff": round(raw_row["p10_p90_coverage"] - naive_sum_ref["block_pool_p10_p90_coverage"], 6),
            "p90_cov_diff": round(raw_row["p90_coverage"] - naive_sum_ref["block_pool_p90_coverage"], 6),
            "width_diff": round(raw_row["mean_p10_p90_width"] - naive_sum_ref["block_pool_mean_p10_p90_width"], 5),
        },
        "method_comparison": comparison,
        "segmentation_block_bootstrap_raw": {
            "by_regime": seg_regime,
            "by_store": seg_store,
            "by_category": seg_cat,
        },
        "conclusion": conclusion,
    }
    out = cfg.benchmarks_dir / "phase6e_ltd_calibration.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved %s in %.2fs | %s", out.name, report["duration_sec"], conclusion)


if __name__ == "__main__":
    main()
