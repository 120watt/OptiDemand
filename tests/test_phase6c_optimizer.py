"""Unit & Codex Gate 6C P0/P1 regression tests for HiGHS MILP optimizer."""

from __future__ import annotations

import numpy as np
import pytest

from optidemand.inventory.config import InventoryPolicyParams
from optidemand.inventory.optimizer import (
    build_candidate_grid,
    compare_allocation_methods,
    solve_exhaustive_tiny,
    solve_milp_highs,
)


def test_milp_matches_exhaustive_with_simultaneous_constraints():
    rng = np.random.default_rng(17)
    m = 200
    d_samples = np.vstack([
        rng.poisson(15.0, size=m),
        rng.poisson(8.0, size=m),
        rng.poisson(25.0, size=m),
        rng.poisson(4.0, size=m),
    ]).astype(np.float64)
    ip = np.array([2.0, 0.0, 5.0, 0.0])
    oho = np.array([2.0, 0.0, 5.0, 0.0])
    prices = np.array([12.0, 6.0, 15.0, 3.0])
    cats = ["FOODS", "FOODS", "HOBBIES", "HOUSEHOLD"]
    params = InventoryPolicyParams(
        mode="lost_sales",
        lead_time_days=7,
        review_period_days=7,
        fixed_ordering_cost=3.0,
        min_order_qty=4,
        case_pack_size=2,
        assumed_gross_margin=0.35,
    )
    grid = build_candidate_grid(d_samples, ip, oho, prices, params, categories=cats, max_candidates_per_sku=6)
    budget = 220.0
    total_cap = 70.0
    cat_budgets = {"FOODS": 110.0, "HOBBIES": 180.0}
    min_fill = 0.55

    ex = solve_exhaustive_tiny(grid, budget=budget, total_capacity=total_cap, category_budgets=cat_budgets, min_portfolio_fill_rate=min_fill)
    hi = solve_milp_highs(grid, budget=budget, total_capacity=total_cap, category_budgets=cat_budgets, min_portfolio_fill_rate=min_fill, mip_rel_gap=0.0)
    assert ex["is_feasible"] and hi["is_feasible"]
    assert hi["status"] == "optimal_on_grid"
    assert hi["is_proven_optimal_on_grid"] is True
    assert hi["expected_relevant_cost"] == pytest.approx(ex["expected_relevant_cost"], abs=1e-4)
    assert hi["budget_utilized"] <= budget + 1e-6
    assert hi["capacity_utilized"] <= total_cap + 1e-6
    assert hi["expected_fill_rate"] >= min_fill - 1e-6
    for q in hi["selected_q"]:
        if q > 0:
            assert q >= 4.0 and q % 2 == 0


def test_moq_exceeding_forecast_demand_and_intermittent_p97_zero():
    # Demand=3, MOQ=10, pack=5, cap=100 -> must include q=10!
    params_ok = InventoryPolicyParams(min_order_qty=10, case_pack_size=5, max_storage_capacity=100.0)
    g_ok = build_candidate_grid(np.full((1, 10), 3.0), np.array([0.0]), np.array([0.0]), np.array([10.0]), params_ok)
    assert 10.0 in g_ok.quantities[0]

    # Insufficient capacity=8 < MOQ=10 -> only q=0 feasible!
    params_tight = InventoryPolicyParams(min_order_qty=10, case_pack_size=5, max_storage_capacity=8.0)
    g_tight = build_candidate_grid(np.full((1, 10), 3.0), np.array([0.0]), np.array([0.0]), np.array([10.0]), params_tight)
    assert list(g_tight.quantities[0]) == [0.0]

    # Highly intermittent demand: 98% zeros, 2% spike of 5 -> P97 == 0 yet E[D] > 0!
    d_int = np.zeros((1, 100))
    d_int[0, :2] = 5.0
    g_int = build_candidate_grid(d_int, np.array([0.0]), np.array([0.0]), np.array([10.0]), InventoryPolicyParams())
    assert len(g_int.quantities[0]) >= 2
    assert np.max(g_int.quantities[0]) >= 5.0


def test_tolerance_optimal_vs_proven_zero_gap_and_baseline_fill_rate_flagging():
    rng = np.random.default_rng(55)
    n, m = 25, 150
    d_samples = np.vstack([rng.poisson(mu, size=m) for mu in rng.uniform(5.0, 40.0, size=n)]).astype(np.float64)
    ip = rng.uniform(0.0, 10.0, size=n)
    prices = rng.uniform(2.0, 18.0, size=n)
    params = InventoryPolicyParams(mode="lost_sales", lead_time_days=7, review_period_days=7, fixed_ordering_cost=2.5, case_pack_size=2)
    grid = build_candidate_grid(d_samples, ip, ip.copy(), prices, params, max_candidates_per_sku=8)

    # Binding fill rate where heuristics may violate; verify ALL methods report feasibility honestly
    comp = compare_allocation_methods(grid, budget=2800.0, min_portfolio_fill_rate=0.60, mip_rel_gap=0.05)
    ms = comp["methods"]
    assert ms["milp_highs"]["is_feasible"] is True
    for _mname, mres in ms.items():
        if mres.get("expected_fill_rate") is not None and mres["expected_fill_rate"] < 0.60 - 1e-6:
            assert mres["is_feasible"] is False
            assert any("min_fill_rate" in v for v in mres["violated_constraints"])
    if ms["milp_highs"]["mip_gap"] is None or ms["milp_highs"]["mip_gap"] > 1e-9:
        assert ms["milp_highs"]["is_proven_optimal_on_grid"] is False


def test_negative_inventory_position_keeps_fill_rate_in_bounds():
    d_samples = np.full((1, 20), 5.0)
    params = InventoryPolicyParams(mode="backorder", lead_time_days=7, review_period_days=7)
    # Negative IP (-10 opening backlog)
    grid = build_candidate_grid(d_samples, np.array([-10.0]), np.array([0.0]), np.array([10.0]), params, max_candidates_per_sku=6)
    res = solve_milp_highs(grid, budget=0.0)
    assert res["expected_fill_rate"] == pytest.approx(0.0)
    assert 0.0 <= res["expected_fill_rate"] <= 1.0
    assert res["expected_backlog_remaining"] == pytest.approx(10.0)


def test_milp_handles_infeasible_budget_and_grid_limited_fill_rate():
    d_samples = np.full((3, 50), 20.0)
    params = InventoryPolicyParams(lead_time_days=7, review_period_days=7, fixed_ordering_cost=2.0)
    grid = build_candidate_grid(d_samples, np.zeros(3), np.zeros(3), np.full(3, 10.0), params, max_candidates_per_sku=5)
    assert solve_milp_highs(grid, budget=-10.0)["status"] == "infeasible"
    assert solve_milp_highs(grid, budget=10.0, min_portfolio_fill_rate=0.99)["status"] == "infeasible"


def test_milp_beats_or_ties_all_feasible_heuristics_and_respects_category_budgets():
    rng = np.random.default_rng(31)
    d_samples = rng.poisson(15.0, size=(12, 100)).astype(np.float64)
    cats = ["FOODS"] * 6 + ["HOBBIES"] * 6
    params = InventoryPolicyParams(lead_time_days=7, review_period_days=7, fixed_ordering_cost=1.5)
    grid = build_candidate_grid(d_samples, np.zeros(12), np.zeros(12), np.full(12, 5.0), params, categories=cats, max_candidates_per_sku=6)
    comp = compare_allocation_methods(grid, budget=350.0, category_budgets={"FOODS": 100.0, "HOBBIES": 180.0}, mip_rel_gap=0.0)
    opt = comp["methods"]["milp_highs"]
    assert opt["is_feasible"] is True
    for hname in ("proportional", "highest_demand_first", "greedy_marginal_benefit"):
        if comp["methods"][hname]["is_feasible"]:
            assert opt["expected_relevant_cost"] <= comp["methods"][hname]["expected_relevant_cost"] + 1e-4
