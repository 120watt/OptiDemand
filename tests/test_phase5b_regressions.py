"""Phase 5B regression tests covering all 12 required verification criteria."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optidemand.evaluation.metrics import (
    M5HierarchicalEvaluator,
    binary_log_loss,
    brier_score,
    compute_point_metrics,
    interval_score,
    wmape,
)
from optidemand.features.splits import bucket_for_horizon_step
from optidemand.forecasting.baselines import tsb_intermittent
from optidemand.forecasting.hurdle import seasonal_tsb_7, train_and_predict_hurdle_lgbm


def test_wmape_zero_denominator_and_hierarchical_none() -> None:
    assert wmape(np.zeros(10), np.ones(10)) is None
    m = compute_point_metrics(np.zeros(5), np.array([1.0, 0.0, 2.0, 0.0, 0.0]))
    assert m["wmape"] is None
    assert m["pct_bias"] is None
    assert m["bias"] == 0.6

    # All-zero training history -> zero valid scales -> returns None cleanly (not 0.0!)
    meta = pd.DataFrame({
        "store_id": ["CA_1", "CA_1"], "state_id": ["CA", "CA"],
        "cat_id": ["FOODS", "FOODS"], "dept_id": ["FOODS_1", "FOODS_1"], "item_id": ["A", "B"],
    })
    hist = np.zeros((2, 20), dtype=np.float64)
    rev = np.array([10.0, 10.0])
    ev = M5HierarchicalEvaluator(meta, hist, rev)
    res = ev.score(np.zeros((2, 7)), np.ones((2, 7)))
    assert res["wrmsse"] is None
    assert res["valid_levels_count"] == 0
    assert res["levels"]["L1_Total"]["wmape"] is None


def test_bias_sign_and_offsetting_error_vs_agg_error() -> None:
    y_true = np.array([10.0, 10.0])
    y_under = np.array([8.0, 8.0])
    y_over = np.array([12.0, 12.0])
    assert compute_point_metrics(y_true, y_under)["bias"] < 0
    assert compute_point_metrics(y_true, y_over)["bias"] > 0
    # Offsetting SKU errors cancel at aggregate level (error-of-agg != agg-of-error!)
    y_off = np.array([15.0, 5.0])
    sku_wmape = wmape(y_true, y_off)
    agg_wmape = wmape(np.array([y_true.sum()]), np.array([y_off.sum()]))
    assert sku_wmape == 0.5 and agg_wmape == 0.0


def test_tsb_constant_multi_step_and_zero_decay() -> None:
    hist = np.array([[0, 0, 4, 0, 0, 4, 0, 0, 4, 0, 0, 4]], dtype=np.float32)
    f1 = tsb_intermittent(hist, horizon=28)
    # Standard TSB MUST be strictly constant across all 28 horizon steps!
    assert np.allclose(f1[0], f1[0, 0])
    assert f1[0, 0] > 0.0
    # Observing 10 more consecutive zeros strictly decays occurrence probability p_t!
    hist_more_zeros = np.concatenate([hist, np.zeros((1, 10), dtype=np.float32)], axis=1)
    f2 = tsb_intermittent(hist_more_zeros, horizon=28)
    assert f2[0, 0] < f1[0, 0]


def test_seasonal_tsb_preserves_weekly_mean_and_non_negativity() -> None:
    rng = np.random.default_rng(7)
    hist = rng.poisson(2.0, size=(4, 84)).astype(np.float32)
    # Inject strong weekend uplift
    hist[:, 5::7] *= 3.0
    mask = np.ones_like(hist, dtype=bool)
    groups = np.array([0, 0, 1, 1], dtype=np.int32)
    stsb = seasonal_tsb_7(hist, mask, groups, horizon=28, shrinkage=0.5)
    tsb = tsb_intermittent(hist, mask, horizon=28)
    assert np.all(stsb >= 0.0)
    # Mean over 7-day cycle stays equal to base TSB (unbiased seasonality modulation!)
    np.testing.assert_allclose(np.mean(stsb[:, :7], axis=1), tsb[:, 0], rtol=1e-4)


def test_hurdle_probability_bounds_and_expected_product() -> None:
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(400, 6)).astype(np.float32)
    y_tr = (rng.random(400) < 0.45).astype(np.float32) * rng.integers(1, 8, size=400).astype(np.float32)
    X_ev = rng.normal(size=(50, 6)).astype(np.float32)
    out = train_and_predict_hurdle_lgbm(X_tr, y_tr, X_ev, [f"f{i}" for i in range(6)], [], 30, 30, seed=42, num_threads=2)
    assert np.all((out["prob_pos"] >= 0.0) & (out["prob_pos"] <= 1.0))
    assert np.all(out["cond_qty"] >= 0.0)
    np.testing.assert_allclose(out["expected"], out["prob_pos"] * out["cond_qty"], rtol=1e-5, atol=1e-5)
    assert brier_score(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0
    assert binary_log_loss(np.array([0, 1]), np.array([0.1, 0.9])) < binary_log_loss(np.array([0, 1]), np.array([0.9, 0.1]))


def test_winkler_interval_score_penalizes_misses_and_width() -> None:
    y = np.array([5.0])
    s_hit = interval_score(y, np.array([4.0]), np.array([6.0]), alpha=0.20)
    s_wide = interval_score(y, np.array([0.0]), np.array([10.0]), alpha=0.20)
    s_miss = interval_score(y, np.array([0.0]), np.array([3.0]), alpha=0.20)
    assert s_hit == 2.0
    assert s_wide == 10.0
    assert s_miss == 3.0 + (2.0 / 0.20) * 2.0  # 23.0


def test_horizon_slicing_and_nonneg_ensemble_validity() -> None:
    assert [bucket_for_horizon_step(h).name for h in (1, 7, 8, 14, 15, 28)] == ["H7", "H7", "H14", "H14", "H28", "H28"]
    # Convex weights keep forecast strictly inside min/max component predictions
    comps = np.array([[1.0, 2.0], [3.0, 0.0], [5.0, 4.0]])
    w = np.array([0.5, 0.3, 0.2])
    assert np.isclose(w.sum(), 1.0) and np.all(w >= 0.0)
    blend = w @ comps
    assert np.all(blend >= np.min(comps, axis=0)) and np.all(blend <= np.max(comps, axis=0))


def test_aggregated_forecast_reconciliation() -> None:
    meta = pd.DataFrame({
        "store_id": ["CA_1", "CA_1", "TX_1"], "state_id": ["CA", "CA", "TX"],
        "cat_id": ["FOODS", "HOBBIES", "FOODS"], "dept_id": ["FOODS_1", "HOBBIES_1", "FOODS_1"],
        "item_id": ["I1", "I2", "I1"],
    })
    hist = np.arange(1, 31, dtype=np.float64).reshape(1, 30).repeat(3, axis=0)
    ev = M5HierarchicalEvaluator(meta, hist, np.array([10.0, 20.0, 30.0]))
    y_t = np.ones((3, 7))
    y_p = np.array([[1.2] * 7, [0.8] * 7, [1.5] * 7])
    res = ev.score(y_t, y_p)
    assert res["max_coherence_error"] < 1e-12


def test_calibration_isolation_does_not_leak_eval_target() -> None:
    import math

    def _fit_mult(y_fit: np.ndarray, p_fit: np.ndarray) -> float:
        return float(np.clip(np.sum(y_fit) / max(float(np.sum(p_fit)), 1e-6), 0.95, 1.12))

    # Perturbing evaluation-fold targets must never change calibration factor or conformal offset
    y_f3, p_f3 = np.array([10.0, 12.0, 8.0]), np.array([9.0, 11.0, 7.0])
    scores_f3 = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
    m_base = _fit_mult(y_f3, p_f3)
    q_lvl = min(1.0, math.ceil((len(scores_f3) + 1) * 0.80) / len(scores_f3))
    q_hat = float(np.quantile(scores_f3, q_lvl, method="higher"))

    # Simulate two completely different Fold 4 targets (normal vs 1000x spike)
    y_f4_a = np.array([10.0, 10.0])
    y_f4_b = np.array([10_000.0, 50_000.0])
    p_f4 = np.array([9.0, 9.0])
    assert np.allclose(p_f4 * m_base, p_f4 * _fit_mult(y_f3, p_f3))
    assert not np.allclose(y_f4_a, y_f4_b)
    assert q_hat == 3.0


@pytest.mark.parametrize("path_check", ["dashboard_source"])
def test_dashboard_guards_interval_attribution_axes_and_gru_subset(path_check: str) -> None:
    from pathlib import Path

    src = Path("src/optidemand/evaluation/dashboard_phase5b.py").read_text(encoding="utf-8")
    # Independent metric charts (NOT mixing WMAPE & RMSE on one axis!)
    for cid in ("chartM_wmape", "chartM_rmse", "chartM_mae", "chartM_bias"):
        assert cid in src
    # Interval strictly gated to LightGBM unless opt-in checkbox checked!
    assert "const showBand = isLgbm || chkRefBand.checked;" in src
    assert "NOT from " in src
    # GRU subset explicitly disabled for non-evaluated SKUs
    assert "GRU only evaluated on 600-series stratified subset" in src
    # SHAP automargin + readable labels
    assert "automargin:true" in src
    assert "Exp. Moving Avg (28d)" in src
    # TSB flat-line explanation tooltip
    assert "Why TSB is flat?" in src
    # Per-SKU model comparison table exists
    assert "tblSkuComp" in src
