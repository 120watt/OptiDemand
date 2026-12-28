"""Deterministic hand-verifiable accounting & Codex Gate 6A P0/P1 regression tests."""

from __future__ import annotations

import numpy as np
import pytest

from optidemand.inventory.config import (
    InventoryPolicyParams,
    apply_order_constraints,
    derive_sku_costs,
)
from optidemand.inventory.policies import (
    POLICY_NAMES,
    PolicyDecisionConfig,
    compute_eoq_order_qty,
    compute_protection_days,
    run_policy_backtest,
)
from optidemand.inventory.simulator import simulate_panel_vectorized, simulate_single_sku


def test_constant_demand_sufficient_inventory_and_exact_costs():
    params = InventoryPolicyParams(
        mode="lost_sales",
        lead_time_days=2,
        review_period_days=1,
        assumed_gross_margin=0.40,  # unit_cost=6.00 on $10 retail
        holding_cost_per_unit_day_override=0.10,
        lost_sale_penalty_override=5.00,
        fixed_ordering_cost=10.0,
        variable_ordering_cost=0.50,
    )
    demand = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
    res = simulate_single_sku(
        demand=demand,
        retail_price=10.0,
        params=params,
        order_fn=lambda t, oh, oo, bo, pos: 0.0,
        initial_on_hand=30.0,
    )
    m = res["metrics"]
    assert m["total_demand"] == 25.0
    assert m["fulfilled_immediate"] == 25.0
    assert m["lost_sales"] == 0.0
    assert m["fill_rate"] == 1.0
    assert m["cycle_service_level"] == 1.0
    assert m["eval_cycles_count"] == 5
    assert m["eval_partial_cycles_count"] == 0
    assert m["ending_on_hand_units"] == 5.0
    assert m["holding_cost"] == pytest.approx(7.50)
    assert m["total_relevant_cost"] == pytest.approx(7.50)
    assert m["simulated_revenue"] == pytest.approx(250.0)
    assert m["cogs_fulfilled_diagnostic"] == pytest.approx(150.0)
    assert m["simulated_gross_profit"] == pytest.approx(100.0)
    assert m["simulated_net_operating_profit"] == pytest.approx(92.50)
    assert m["net_inventory_cost_consumed_diagnostic"] == pytest.approx(150.0)


def test_fulfilled_vs_lost_sale_economic_ranking_never_rewards_stockouts():
    # Codex Gate 6A counterexample: $10 retail, 30% margin -> unit_cost=$7, lost_margin=$3
    params = InventoryPolicyParams(
        mode="lost_sales",
        lead_time_days=1,
        review_period_days=1,
        assumed_gross_margin=0.30,
        holding_cost_per_unit_day_override=0.0,
        fixed_ordering_cost=0.0,
    )
    res_fulfill = simulate_single_sku(
        demand=np.array([1.0]),
        retail_price=10.0,
        params=params,
        order_fn=lambda t, oh, oo, bo, pos: 0.0,
        initial_on_hand=1.0,
    )
    res_stockout = simulate_single_sku(
        demand=np.array([1.0]),
        retail_price=10.0,
        params=params,
        order_fn=lambda t, oh, oo, bo, pos: 0.0,
        initial_on_hand=0.0,
    )
    assert res_fulfill["metrics"]["total_relevant_cost"] == pytest.approx(0.0)
    assert res_stockout["metrics"]["total_relevant_cost"] == pytest.approx(3.0)
    assert res_fulfill["metrics"]["total_relevant_cost"] < res_stockout["metrics"]["total_relevant_cost"]
    assert res_fulfill["metrics"]["simulated_net_operating_profit"] == pytest.approx(3.0)
    assert res_stockout["metrics"]["simulated_net_operating_profit"] == pytest.approx(0.0)
    assert "total_cost_incl_net_procurement" not in res_fulfill["metrics"]


def test_protection_horizon_exact_formula_and_order_dates():
    assert compute_protection_days(lead_time_days=0, review_period_days=1) == 1
    assert compute_protection_days(lead_time_days=1, review_period_days=1) == 1
    assert compute_protection_days(lead_time_days=7, review_period_days=7) == 13
    assert compute_protection_days(lead_time_days=0, review_period_days=7) == 7

    # L=1, R=1 with constant demand=3 and initial=3: target S=3 (P=1, NOT 2!)
    params = InventoryPolicyParams(
        mode="lost_sales", lead_time_days=1, review_period_days=1, target_service_level=0.50
    )
    res = run_policy_backtest(
        policy_name="lgbm_forecast_driven",
        demand=np.full((1, 5), 3.0),
        retail_prices=np.array([10.0]),
        params=params,
        hist_daily_mean=np.array([3.0]),
        hist_daily_std=np.array([0.0]),
        forecast_providers={"lgbm": lambda t, h: np.full((1, h), 3.0)},
        initial_on_hand=np.array([3.0]),
        record_sku_traces=True,
    )
    assert res["protection_period_days"] == 1
    # Day 0: start 3, demand 3 -> oh 0 -> S=3 -> order 3 (arrives day 1 SOD!)
    assert res["traces"]["order_qty"][0, 0] == pytest.approx(3.0)
    assert res["traces"]["receipts_scheduled"][0, 1] == pytest.approx(3.0)
    assert res["metrics"]["lost_sales"] == pytest.approx(0.0)


def test_periodic_ss_policy_no_skipped_review_stockout():
    # L=2, R=4 -> P = 4 + (2-1) = 5. If `s` had used lead-only (2*2=4), review at t=0 with oh=5
    # would skip ordering and stock out at t=3..4 before next order arrives at t=6!
    params = InventoryPolicyParams(
        mode="lost_sales",
        lead_time_days=2,
        review_period_days=4,
        review_offset=0,
        target_service_level=0.50,
    )
    res = run_policy_backtest(
        policy_name="ss_policy",
        demand=np.full((1, 10), 2.0),
        retail_prices=np.array([10.0]),
        params=params,
        hist_daily_mean=np.array([2.0]),
        hist_daily_std=np.array([0.0]),
        forecast_providers={"lgbm": lambda t, h: np.full((1, h), 2.0)},
        initial_on_hand=np.array([7.0]),  # after t=0 demand of 2 -> oh=5 <= s=10!
        record_sku_traces=True,
    )
    assert res["traces"]["order_qty"][0, 0] > 0.0
    # Next review at t=4 orders for t=6..9; demand t=1..5 (10 units) vs 5 available -> only unavoidable initial deficit
    # With starting oh=12 (post t=0 = 10 == s), zero stockout occurs!
    res_ok = run_policy_backtest(
        policy_name="ss_policy",
        demand=np.full((1, 10), 2.0),
        retail_prices=np.array([10.0]),
        params=params,
        hist_daily_mean=np.array([2.0]),
        hist_daily_std=np.array([0.0]),
        forecast_providers={"lgbm": lambda t, h: np.full((1, h), 2.0)},
        initial_on_hand=np.array([12.0]),
    )
    assert res_ok["metrics"]["lost_sales"] == 0.0


def test_zero_demand_handles_denominators_cleanly():
    params = InventoryPolicyParams(mode="lost_sales", lead_time_days=1, review_period_days=1)
    res = simulate_single_sku(
        demand=np.zeros(7),
        retail_price=5.0,
        params=params,
        order_fn=lambda t, oh, oo, bo, pos: 0.0,
        initial_on_hand=0.0,
    )
    m = res["metrics"]
    assert m["fill_rate"] is None
    assert m["days_of_inventory"] is None
    assert m["inventory_turnover_annualized"] is None
    assert m["cycle_service_level"] == 1.0
    assert m["cycle_service_level_pos_demand"] is None
    assert m["total_relevant_cost"] == 0.0


def test_cycle_boundaries_daily_and_nonzero_offset_mid_cycle_warmup():
    params_daily = InventoryPolicyParams(mode="lost_sales", lead_time_days=1, review_period_days=1)
    r_d = simulate_single_sku(
        demand=np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
        retail_price=10.0,
        params=params_daily,
        order_fn=lambda t, oh, oo, bo, pos: 0.0,
        initial_on_hand=3.0,
    )
    # 5 daily review cycles: days 0,1,2 OK; days 3,4 stockout -> CSL = 3/5 = 0.6
    assert r_d["metrics"]["eval_cycles_count"] == 5
    assert r_d["metrics"]["eval_partial_cycles_count"] == 0
    assert r_d["metrics"]["cycle_service_level"] == pytest.approx(0.6)

    params_wk = InventoryPolicyParams(
        mode="lost_sales", lead_time_days=1, review_period_days=7, review_offset=6, warm_up_days=3
    )
    r_w = simulate_single_sku(
        demand=np.zeros(21),  # eval: t=3..20 -> [3..6]=4d partial, [7..13]=7d complete, [14..20]=7d complete
        retail_price=10.0,
        params=params_wk,
        order_fn=lambda t, oh, oo, bo, pos: 0.0,
        initial_on_hand=0.0,
    )
    assert r_w["metrics"]["eval_cycles_count"] == 2
    assert r_w["metrics"]["eval_partial_cycles_count"] == 1


def test_warmup_backlog_fifo_keeps_eventual_fill_rate_within_bounds():
    params = InventoryPolicyParams(
        mode="backorder",
        lead_time_days=1,
        review_period_days=1,
        warm_up_days=1,
        apply_terminal_backlog_liability=True,
        backorder_event_penalty_override=2.0,
        backorder_holding_per_unit_day_override=0.0,
        holding_cost_per_unit_day_override=0.0,
    )
    # Warm-up t=0: demand=10, oh=0 -> opening backlog entering eval t=1 is 10.
    # Eval t=1: receive 12 -> clears 10 opening backlog (leaving 2), demand=4 -> imm=2, eval_bo=2.
    # Eval t=2: receive 2 -> clears 2 eval_bo, demand=0.
    res = simulate_single_sku(
        demand=np.array([10.0, 4.0, 0.0]),
        retail_price=10.0,
        params=params,
        order_fn=lambda t, oh, oo, bo, pos: 0.0,
        initial_on_hand=0.0,
        initial_orders=[(1, 12.0), (2, 2.0)],
    )
    m = res["metrics"]
    assert m["fulfilled_opening_backlog"] == pytest.approx(10.0)
    assert m["fulfilled_eval_backlog"] == pytest.approx(2.0)
    assert m["fill_rate"] == pytest.approx(0.5)
    assert m["eventual_fill_rate"] == pytest.approx(1.0)
    assert 0.0 <= m["eventual_fill_rate"] <= 1.0


def test_zero_opening_inventory_and_complete_stockout():
    params = InventoryPolicyParams(
        mode="lost_sales",
        lead_time_days=3,
        review_period_days=1,
        lost_sale_penalty_override=4.0,
        holding_cost_per_unit_day_override=0.2,
    )
    res = simulate_single_sku(
        demand=np.array([3.0, 2.0, 4.0]),
        retail_price=10.0,
        params=params,
        order_fn=lambda t, oh, oo, bo, pos: 0.0,
        initial_on_hand=0.0,
    )
    m = res["metrics"]
    assert m["fulfilled_immediate"] == 0.0
    assert m["lost_sales"] == 9.0
    assert m["fill_rate"] == 0.0
    assert m["stockout_day_rate"] == 1.0
    assert m["stockout_cost"] == pytest.approx(36.0)


def test_partial_fulfillment_and_lost_sales_conservation():
    params = InventoryPolicyParams(mode="lost_sales", lead_time_days=2, review_period_days=1)
    res = simulate_single_sku(
        demand=np.array([4.0, 8.0, 3.0]),
        retail_price=10.0,
        params=params,
        order_fn=lambda t, oh, oo, bo, pos: 0.0,
        initial_on_hand=10.0,
    )
    assert res["metrics"]["fulfilled_immediate"] == 10.0
    assert res["metrics"]["lost_sales"] == 5.0
    assert res["metrics"]["ending_on_hand_units"] == 0.0


def test_multiple_initial_receipts_coincident_and_beyond_horizon():
    params = InventoryPolicyParams(mode="lost_sales", lead_time_days=2, review_period_days=1)
    # Coincident initial receipts on day 1 (3+2=5), plus beyond-horizon arrival on day 10 (qty=7)
    res = simulate_single_sku(
        demand=np.array([2.0, 2.0, 2.0, 2.0, 2.0]),
        retail_price=10.0,
        params=params,
        order_fn=lambda t, oh, oo, bo, pos: 4.0 if t == 0 else 0.0,
        initial_on_hand=3.0,
        initial_orders=[(1, 3.0), (1, 2.0), (10, 7.0)],
    )
    assert res["ledger"][1]["receipts_scheduled"] == 5.0
    assert res["ledger"][2]["receipts_scheduled"] == 4.0
    assert res["metrics"]["ending_on_order_units"] == 7.0
    assert res["metrics"]["ending_on_hand_units"] == 2.0


def test_zero_lead_time_lost_sales_and_backorder_settlement():
    params_ls = InventoryPolicyParams(mode="lost_sales", lead_time_days=0, review_period_days=1)
    r_ls = simulate_single_sku(
        demand=np.array([5.0, 5.0, 5.0]),
        retail_price=10.0,
        params=params_ls,
        order_fn=lambda t, oh, oo, bo, pos: 5.0 if oh < 5.0 else 0.0,
        initial_on_hand=5.0,
    )
    assert r_ls["ledger"][0]["receipts_same_day"] == 5.0
    assert r_ls["ledger"][0]["closing_on_hand"] == 5.0
    assert r_ls["metrics"]["lost_sales"] == 0.0

    # Backorder with L=0 and settle_same_day_backorder=True: clears backlog without changing fulfilled_immediate!
    params_bo = InventoryPolicyParams(
        mode="backorder",
        lead_time_days=0,
        review_period_days=1,
        settle_same_day_backorder=True,
        holding_cost_per_unit_day_override=1.0,
        backorder_holding_per_unit_day_override=1.0,
        backorder_event_penalty_override=2.0,
        apply_terminal_backlog_liability=False,
    )
    r_bo = simulate_single_sku(
        demand=np.array([6.0]),
        retail_price=10.0,
        params=params_bo,
        order_fn=lambda t, oh, oo, bo, pos: 6.0,
        initial_on_hand=2.0,
    )
    row = r_bo["ledger"][0]
    assert row["fulfilled_immediate"] == 2.0
    assert row["new_backorder"] == 4.0
    assert row["fulfilled_backorder"] == 4.0
    assert row["closing_backorder"] == 0.0
    assert row["closing_on_hand"] == 2.0  # 6 received - 4 backorder cleared = 2!
    assert r_bo["metrics"]["backorder_daily_cost"] == 0.0


def test_variable_lead_time_and_supplier_delays():
    params = InventoryPolicyParams(mode="lost_sales", lead_time_days=1, review_period_days=1)
    lt_sched = np.array([3, 1, 1, 1, 1], dtype=np.int32)
    res = simulate_single_sku(
        demand=np.zeros(5),
        retail_price=10.0,
        params=params,
        order_fn=lambda t, oh, oo, bo, pos: 10.0 if t == 0 else (7.0 if t == 1 else 0.0),
        initial_on_hand=0.0,
        lead_time_schedule=lt_sched,
    )
    assert res["ledger"][2]["receipts_scheduled"] == 7.0
    assert res["ledger"][3]["receipts_scheduled"] == 10.0
    assert res["ledger"][4]["closing_on_hand"] == 17.0


def test_terminal_backlog_liability_penalizes_unresolved_backlog():
    params = InventoryPolicyParams(
        mode="backorder",
        lead_time_days=2,
        review_period_days=1,
        apply_terminal_backlog_liability=True,
        backorder_event_penalty_override=3.0,
        backorder_holding_per_unit_day_override=0.0,
        holding_cost_per_unit_day_override=0.0,
    )
    res = simulate_single_sku(
        demand=np.array([5.0]),
        retail_price=10.0,
        params=params,
        order_fn=lambda t, oh, oo, bo, pos: 0.0,
        initial_on_hand=0.0,
    )
    # Event cost = 5*3 = 15, plus terminal backlog continuation liability = 5*3 = 15 -> total = 30
    assert res["metrics"]["terminal_backlog_liability"] == pytest.approx(15.0)
    assert res["metrics"]["total_relevant_cost"] == pytest.approx(30.0)


def test_moq_case_pack_and_both_capacity_bases_with_backlog():
    params_pos = InventoryPolicyParams(
        min_order_qty=10, case_pack_size=6, max_storage_capacity=20.0, capacity_basis="position"
    )
    # With oh=15, oo=0, bo=10 -> position used=5 -> room=15 -> max_feas=12 (can exceed physical cap!)
    q_pos = apply_order_constraints(
        np.array([12.0]), np.array([15.0]), np.array([0.0]), np.array([10.0]), params_pos
    )
    assert q_pos[0] == 12.0

    params_phys = InventoryPolicyParams(
        min_order_qty=10, case_pack_size=6, max_storage_capacity=20.0, capacity_basis="on_hand_plus_order"
    )
    # Physical cap: used=15 -> room=5 < MOQ 10 -> clamped to 0!
    q_phys = apply_order_constraints(
        np.array([12.0]), np.array([15.0]), np.array([0.0]), np.array([10.0]), params_phys
    )
    assert q_phys[0] == 0.0


def test_retail_price_not_silently_equated_to_wholesale_cost():
    params = InventoryPolicyParams(assumed_gross_margin=0.30)
    costs = derive_sku_costs(np.array([10.0]), params)
    assert costs.unit_cost[0] == pytest.approx(7.0)
    assert costs.lost_sale_penalty[0] == pytest.approx(3.0)


def test_single_sku_matches_vectorized_panel_and_warm_up_isolation():
    params = InventoryPolicyParams(
        mode="lost_sales",
        lead_time_days=2,
        review_period_days=2,
        warm_up_days=3,
        fixed_ordering_cost=5.0,
    )
    demand = np.array([2.0, 0.0, 4.0, 3.0, 1.0, 5.0, 2.0, 0.0, 3.0])
    single = simulate_single_sku(
        demand=demand,
        retail_price=8.0,
        params=params,
        order_fn=lambda t, oh, oo, bo, pos: max(0.0, 10.0 - pos),
        initial_on_hand=6.0,
    )
    panel = simulate_panel_vectorized(
        demand=demand[None, :],
        retail_prices=np.array([8.0]),
        params=params,
        order_fn=lambda t, oh, oo, bo, pos: np.maximum(0.0, 10.0 - pos),
        initial_on_hand=np.array([6.0]),
    )
    assert single["metrics"] == panel["metrics"]
    assert panel["metrics"]["eval_days"] == 6


def test_all_seven_policies_causal_perturbation_and_true_pipeline_no_double_order():
    rng = np.random.default_rng(7)
    n, t_hist, t_eval = 6, 30, 28
    hist_d = rng.poisson(2.0, size=(n, t_hist)).astype(np.float64)
    eval_d_a = rng.poisson(2.0, size=(n, t_eval)).astype(np.float64)
    eval_d_b = eval_d_a.copy()
    # Perturb future demand strictly after t=10
    eval_d_b[:, 11:] += 50.0

    # Strictly pre-evaluation historical statistics (ZERO leakage from eval_d!)
    mu = np.mean(hist_d, axis=1)
    sd = np.std(hist_d, axis=1, ddof=1)
    prices = np.full(n, 4.0)
    params = InventoryPolicyParams(
        mode="lost_sales", lead_time_days=7, review_period_days=7, warm_up_days=0
    )

    def _make_providers(full_eval: np.ndarray):
        def _causal_fc(t: int, h: int) -> np.ndarray:
            # Causal trailing mean using only hist_d + eval_d[:, :t+1]
            obs = np.concatenate([hist_d, full_eval[:, : t + 1]], axis=1)
            m = np.mean(obs[:, -28:], axis=1, keepdims=True)
            return np.repeat(m, h, axis=1)

        return {k: _causal_fc for k in ("ma28", "snaive7", "lgbm", "stsb7")}

    emp_fn = lambda t, p, sl: np.full(n, 4.0)  # noqa: E731

    for pname in POLICY_NAMES:
        ra = run_policy_backtest(
            policy_name=pname,
            demand=eval_d_a,
            retail_prices=prices,
            params=params,
            hist_daily_mean=mu,
            hist_daily_std=sd,
            forecast_providers=_make_providers(eval_d_a),
            cum_error_quantile_fn=emp_fn,
            record_sku_traces=True,
        )
        rb = run_policy_backtest(
            policy_name=pname,
            demand=eval_d_b,
            retail_prices=prices,
            params=params,
            hist_daily_mean=mu,
            hist_daily_std=sd,
            forecast_providers=_make_providers(eval_d_b),
            cum_error_quantile_fn=emp_fn,
            record_sku_traces=True,
        )
        # Future perturbation after t=10 MUST NOT change ANY decision at t <= 10!
        np.testing.assert_allclose(ra["traces"]["order_qty"][:, :11], rb["traces"]["order_qty"][:, :11])

        # Genuine outstanding pipeline arriving on day 5 (NOT day 0!) prevents duplicate ordering
        pipe = np.zeros((n, 6), dtype=np.float64)
        pipe[:, 5] = 10_000.0
        rp = run_policy_backtest(
            policy_name=pname,
            demand=eval_d_a,
            retail_prices=prices,
            params=params,
            hist_daily_mean=mu,
            hist_daily_std=sd,
            forecast_providers=_make_providers(eval_d_a),
            cum_error_quantile_fn=emp_fn,
            initial_pipeline=pipe,
        )
        assert rp["metrics"]["order_count"] == 0


def test_validation_rejects_nan_inf_fractional_lt_bad_shapes_and_silent_fallback():
    with pytest.raises(ValueError):
        InventoryPolicyParams(lead_time_days=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InventoryPolicyParams(lost_sale_penalty_override=-1.0)
    with pytest.raises(ValueError):
        simulate_single_sku(
            demand=np.array([1.0, 2.0]),
            retail_price=5.0,
            params=InventoryPolicyParams(),
            order_fn=lambda t, oh, oo, bo, pos: 0.0,
            lead_time_schedule=np.array([1.5, 1.0]),
        )
    # Broadcast shape (1, P) rejected for N=2 SKUs
    with pytest.raises(ValueError):
        run_policy_backtest(
            policy_name="lgbm_forecast_driven",
            demand=np.ones((2, 5)),
            retail_prices=np.array([5.0, 5.0]),
            params=InventoryPolicyParams(lead_time_days=1, review_period_days=1),
            hist_daily_mean=np.array([1.0, 1.0]),
            hist_daily_std=np.array([0.2, 0.2]),
            forecast_providers={"lgbm": lambda t, h: np.ones((1, h))},
        )
    # Silent uncertainty-aware fallback blocked by default
    with pytest.raises(ValueError):
        run_policy_backtest(
            policy_name="lgbm_uncertainty_aware",
            demand=np.ones((2, 5)),
            retail_prices=np.array([5.0, 5.0]),
            params=InventoryPolicyParams(lead_time_days=1, review_period_days=1),
            hist_daily_mean=np.array([1.0, 1.0]),
            hist_daily_std=np.array([0.2, 0.2]),
            forecast_providers={"lgbm": lambda t, h: np.ones((2, h))},
            cum_error_quantile_fn=None,
            decision_cfg=PolicyDecisionConfig("lgbm_uncertainty_aware"),
        )


def test_eoq_edge_cases():
    d = np.array([0.0, 2.0, 2.0, 2.0])
    k = np.array([10.0, 0.0, 10.0, 10.0])
    h = np.array([0.1, 0.1, 0.0, 0.1])
    q = compute_eoq_order_qty(d, k, h, min_cycle_days=7.0, max_cycle_days=28.0)
    assert np.all(np.isfinite(q))
    assert q[0] == 0.0
    assert q[1] == pytest.approx(14.0)  # K=0 -> min_cycle_days
    assert q[2] == pytest.approx(56.0)  # h=0, K>0 -> max_cycle_days
    assert 14.0 <= q[3] <= 56.0
