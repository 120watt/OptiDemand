"""Unit & Codex Gate 6B P0/P1 regression tests for Monte Carlo and residual pooling."""

from __future__ import annotations

import numpy as np
import pytest

from optidemand.inventory.config import InventoryPolicyParams
from optidemand.inventory.monte_carlo import (
    DEFAULT_STRESS_SCENARIOS,
    CumulativeResidualPool,
    StressScenario,
    compute_sku_protection_plan,
    run_mc_policy_comparison,
    solve_fill_rate_order_up_to,
    validate_ltd_distribution,
)


def test_moving_block_preserves_temporal_correlation_and_does_not_sum_daily_p90():
    rng = np.random.default_rng(123)
    n, t_oof = 20, 120
    resid = np.zeros((n, t_oof))
    for t in range(1, t_oof):
        resid[:, t] = 0.85 * resid[:, t - 1] + rng.normal(0.0, 1.0, size=n)
    yhat = np.full((n, t_oof), 5.0)
    y_train = np.maximum(yhat + resid, 0.0)
    # Genuine held-out future validation window (disjoint from residual pool!)
    y_hold = np.maximum(yhat[:, :7] + 0.85 * resid[:, -1:] + rng.normal(0.0, 1.0, size=(n, 7)), 0.0)
    pool = CumulativeResidualPool(y_oof=y_train, yhat_oof=yhat, min_own_blocks=20)

    p_days = 7
    samples = pool.sample_protection_demand(
        yhat_cum=np.full(n, 35.0), protection_days=p_days, n_paths=1000, seed=42
    )
    assert samples.shape == (n, 1000)
    assert np.all(samples >= 0.0)
    daily_p90 = np.quantile(y_train, 0.90, axis=1)
    naive_sum_p90 = daily_p90 * p_days
    val = validate_ltd_distribution(
        y_future_cum=np.sum(y_hold, axis=1),
        yhat_future_cum=np.full(n, 35.0),
        pool=pool,
        protection_days=p_days,
        daily_std_baseline=np.std(y_train, axis=1, ddof=1),
        naive_sum_daily_p90=naive_sum_p90,
    )
    assert val["block_pool_mean_p90"] < val["naive_sum_daily_p90_mean"]


def test_forced_fallback_preserves_common_store_shock_and_signed_quantiles():
    # T_oof = 10 < min_own_blocks = 20 forces hierarchical normalized fallback!
    shock = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, -3.0, 2.0])
    yhat = np.full((2, 10), 4.0)
    y = yhat + shock[None, :]  # identical shock across both SKUs in CA_1
    pool = CumulativeResidualPool(y_oof=y, yhat_oof=yhat, store_ids=["CA_1", "CA_1"], min_own_blocks=20)
    s_fb = pool.sample_protection_demand(np.array([4.0, 4.0]), 1, n_paths=400, seed=11, common_store_shocks=True)
    # Identical donor shock rows -> perfect correlation preserved in fallback!
    assert float(np.corrcoef(s_fb[0], s_fb[1])[0, 1]) > 0.99

    # Signed residual quantiles (negative P10/P50/P90/P95 preserved before clipping final demand)
    neg_y = np.full((1, 5), 2.0)
    neg_yh = np.full((1, 5), 5.0)  # constant residual = -3.0, norm = -3 / sqrt(5)
    neg_pool = CumulativeResidualPool(y_oof=neg_y, yhat_oof=neg_yh, min_own_blocks=20)
    qs = neg_pool.signed_residual_quantiles(1, (0.10, 0.50, 0.90, 0.95), yhat_cum_current=np.array([20.0]))
    # Scaled by sqrt(20) / sqrt(5) = 2.0 -> all signed residual quantiles == -6.0!
    for q in (0.10, 0.50, 0.90, 0.95):
        assert qs[q][0] == pytest.approx(-6.0)


def test_uncentered_vs_centered_bias_and_circular_wrap():
    n, t_oof = 2, 5
    yhat = np.full((n, t_oof), 3.0)
    y = np.full((n, t_oof), 5.0)
    # P=12 > T_oof=5 triggers multiple circular wraps!
    pool_unc = CumulativeResidualPool(y_oof=y, yhat_oof=yhat, centered=False, min_own_blocks=1)
    ss_unc = pool_unc.empirical_safety_stock_quantile(protection_days=12, target_service_level=0.90)
    np.testing.assert_allclose(ss_unc, np.full(n, 24.0))

    pool_cen = CumulativeResidualPool(y_oof=y, yhat_oof=yhat, centered=True, min_own_blocks=1)
    ss_cen = pool_cen.empirical_safety_stock_quantile(protection_days=12, target_service_level=0.90)
    np.testing.assert_allclose(ss_cen, np.zeros(n))


def test_fill_rate_solver_and_cycle_sl_distinction():
    rng = np.random.default_rng(9)
    d = rng.poisson(10.0, size=5000).astype(np.float64)
    s_fill = solve_fill_rate_order_up_to(d, target_fill_rate=0.95)
    achieved_fill = 1.0 - float(np.mean(np.maximum(d - s_fill, 0.0))) / float(np.mean(d))
    assert achieved_fill >= 0.949
    plan = compute_sku_protection_plan(d, inventory_position=5.0, target_cycle_sl=0.90, target_fill_rate=0.95)
    assert plan["recommended_order_qty"] >= 0.0
    assert plan["expected_shortage_after_order"] <= plan["expected_shortage_without_order"]
    assert plan["order_up_to_cycle_sl"] != plan["order_up_to_fill_rate"]


def test_single_path_returns_none_se_and_invalid_batch_rejected():
    rng = np.random.default_rng(4)
    n, t_oof, t_eval = 4, 40, 20
    yhat_oof = np.full((n, t_oof), 3.0)
    y_oof = rng.poisson(3.0, size=(n, t_oof)).astype(np.float64)
    pool = CumulativeResidualPool(y_oof=y_oof, yhat_oof=yhat_oof, store_ids=["CA_1"] * n, min_own_blocks=20)
    params = InventoryPolicyParams(mode="lost_sales", lead_time_days=3, review_period_days=7)
    providers = {k: (lambda t, h: np.full((n, h), 3.0)) for k in ("ma28", "snaive7", "lgbm", "stsb7")}

    with pytest.raises(ValueError):
        run_mc_policy_comparison(
            ("lgbm_forecast_driven",), np.full((n, t_eval), 3.0), np.full(n, 5.0),
            params, np.full(n, 3.0), np.full(n, 1.5), pool, providers, n_paths=2, batch_size=0,
        )

    r1 = run_mc_policy_comparison(
        ("lgbm_forecast_driven", "lgbm_uncertainty_aware"),
        np.full((n, t_eval), 3.0), np.full(n, 5.0), params,
        np.full(n, 3.0), np.full(n, 1.5), pool, providers,
        n_paths=1, batch_size=1, seed=99,
        scenario=StressScenario("var_delay", "test", variable_delay_probs=((0, 0.5), (2, 0.5))),
    )
    assert r1["policies"]["lgbm_forecast_driven"]["mc_standard_error"] is None
    assert r1["paired_crn_diffs"]["lgbm_uncertainty_aware_minus_lgbm_forecast_driven"]["mc_se_diff"] is None


def test_mc_crn_reproducibility_and_stress_scenarios():
    rng = np.random.default_rng(4)
    n, t_oof, t_eval = 4, 60, 28
    yhat_oof = np.full((n, t_oof), 3.0)
    y_oof = rng.poisson(3.0, size=(n, t_oof)).astype(np.float64)
    pool = CumulativeResidualPool(y_oof=y_oof, yhat_oof=yhat_oof, store_ids=["CA_1"] * n, min_own_blocks=20)
    yhat_eval = np.full((n, t_eval), 3.0)
    prices = np.full(n, 5.0)
    params = InventoryPolicyParams(mode="lost_sales", lead_time_days=5, review_period_days=7, warm_up_days=0)
    providers = {k: (lambda t, h: np.full((n, h), 3.0)) for k in ("ma28", "snaive7", "lgbm", "stsb7")}

    r1 = run_mc_policy_comparison(
        policies=("lgbm_forecast_driven", "lgbm_uncertainty_aware"),
        yhat_daily=yhat_eval, retail_prices=prices, base_params=params,
        hist_daily_mean=np.full(n, 3.0), hist_daily_std=np.full(n, 1.7),
        pool=pool, forecast_providers=providers, n_paths=20, batch_size=10,
        seed=99, scenario=DEFAULT_STRESS_SCENARIOS[0], record_fan_sku_idx=0,
    )
    r2 = run_mc_policy_comparison(
        policies=("lgbm_forecast_driven", "lgbm_uncertainty_aware"),
        yhat_daily=yhat_eval, retail_prices=prices, base_params=params,
        hist_daily_mean=np.full(n, 3.0), hist_daily_std=np.full(n, 1.7),
        pool=pool, forecast_providers=providers, n_paths=20, batch_size=10,
        seed=99, scenario=DEFAULT_STRESS_SCENARIOS[0],
    )
    assert r1["policies"]["lgbm_uncertainty_aware"]["mean_relevant_cost"] == pytest.approx(
        r2["policies"]["lgbm_uncertainty_aware"]["mean_relevant_cost"]
    )
    assert r1["fan_chart_on_hand"] is not None
    assert "lgbm_uncertainty_aware_minus_lgbm_forecast_driven" in r1["paired_crn_diffs"]

    r_stress = run_mc_policy_comparison(
        policies=("lgbm_uncertainty_aware",),
        yhat_daily=yhat_eval, retail_prices=prices, base_params=params,
        hist_daily_mean=np.full(n, 3.0), hist_daily_std=np.full(n, 1.7),
        pool=pool, forecast_providers=providers, n_paths=20, batch_size=10,
        seed=99, scenario=DEFAULT_STRESS_SCENARIOS[3],
    )
    assert r_stress["scenario"]["synthetic_stress"] is True
    assert r_stress["policies"]["lgbm_uncertainty_aware"]["mean_relevant_cost"] > r1["policies"]["lgbm_uncertainty_aware"]["mean_relevant_cost"]
