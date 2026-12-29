"""Phase 6D audit, oracle, monotonicity, API regression, and protection-period proof tests."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from optidemand.inventory.config import InventoryPolicyParams
from optidemand.inventory.lab_server import app
from optidemand.inventory.optimizer import (
    _validate_milp_incumbent,
    build_candidate_grid,
    compare_allocation_methods,
    diagnose_infeasibility,
    solve_exhaustive_tiny,
    solve_milp_highs,
)
from optidemand.inventory.policies import compute_protection_days, run_policy_backtest
from optidemand.inventory.simulator import simulate_single_sku


def test_protection_period_exact_hand_calculated_L0_L1_L7_L21():
    # Prove P = R + max(L - 1, 0) matches exact EOD-order / SOD-receipt timing
    cases = [
        (0, 1, 1),
        (0, 7, 7),
        (1, 1, 1),
        (1, 4, 4),
        (1, 7, 7),
        (7, 1, 7),
        (7, 4, 10),
        (7, 7, 13),
        (7, 14, 20),
        (21, 1, 21),
        (21, 7, 27),
    ]
    for lt, rp, expected_p in cases:
        assert compute_protection_days(lt, rp) == expected_p
        # With constant demand=2.0, zero std, exact opening stock = 2 * expected_p, zero stockouts occur!
        params = InventoryPolicyParams(
            mode="lost_sales",
            lead_time_days=lt,
            review_period_days=rp,
            review_offset=0,
            target_service_level=0.50,
            fixed_ordering_cost=0.0,
        )
        t_len = expected_p + rp + 10
        res = run_policy_backtest(
            policy_name="lgbm_forecast_driven",
            demand=np.full((1, t_len), 2.0),
            retail_prices=np.array([5.0]),
            params=params,
            hist_daily_mean=np.array([2.0]),
            hist_daily_std=np.array([0.0]),
            forecast_providers={"lgbm": lambda t, h: np.full((1, h), 2.0)},
            initial_on_hand=np.array([2.0 * expected_p + 2.0]),  # covers day 0 + P future days!
            assert_conservation=True,
        )
        assert res["protection_period_days"] == expected_p
        assert res["metrics"]["lost_sales"] == 0.0


def test_randomized_small_instances_highs_matches_exhaustive_oracle():
    rng = np.random.default_rng(2026)
    for trial in range(8):
        n = 4
        m = 60
        d_samples = np.vstack([rng.poisson(rng.uniform(2.0, 20.0), size=m) for _ in range(n)]).astype(np.float64)
        ip = rng.integers(-2, 8, size=n).astype(np.float64)
        oho = np.maximum(ip, 0.0)
        prices = rng.uniform(2.0, 15.0, size=n)
        cats = ["FOODS", "FOODS", "HOBBIES", "HOUSEHOLD"]
        params = InventoryPolicyParams(
            mode="lost_sales" if trial % 2 == 0 else "backorder",
            lead_time_days=7,
            review_period_days=7,
            fixed_ordering_cost=float(rng.choice([0.0, 2.0, 4.0])),
            min_order_qty=int(rng.choice([0, 2, 4])),
            case_pack_size=int(rng.choice([1, 2])),
            assumed_gross_margin=0.30,
        )
        grid = build_candidate_grid(d_samples, ip, oho, prices, params, categories=cats, max_candidates_per_sku=5)
        unc_sp = sum(float(grid.spends[i][int(np.argmin(grid.expected_costs[i]))]) for i in range(n))
        budget = float(unc_sp * rng.uniform(0.25, 0.85))
        cap = float(np.sum(oho) + sum(float(np.max(q)) for q in grid.quantities) * 0.7)
        ex = solve_exhaustive_tiny(grid, budget=budget, total_capacity=cap)
        hi = solve_milp_highs(grid, budget=budget, total_capacity=cap, mip_rel_gap=0.0, compute_diagnostics=False)
        assert ex["is_feasible"] == hi["is_feasible"]
        if ex["is_feasible"]:
            # Compare EXACT unrounded objective values (no cent rounding masking!)
            raw_hi_cost = sum(float(grid.expected_costs[i][hi["selected_k"][i]]) for i in range(n))
            raw_ex_cost = sum(float(grid.expected_costs[i][ex["selected_k"][i]]) for i in range(n))
            raw_hi_spend = sum(float(grid.spends[i][hi["selected_k"][i]]) for i in range(n))
            raw_hi_cap = float(np.sum(grid.on_hand_plus_order + hi["selected_q"]))
            assert hi["expected_relevant_cost_exact"] == pytest.approx(raw_hi_cost, abs=1e-12)
            assert raw_hi_cost == pytest.approx(raw_ex_cost, abs=1e-7)
            assert raw_hi_spend <= budget + 1e-6
            assert raw_hi_cap <= cap + 1e-6
            for q in hi["selected_q"]:
                if q > 0:
                    assert q >= params.min_order_qty
                    assert q % params.case_pack_size == 0


def test_optimizer_budget_and_constraint_monotonicity():
    rng = np.random.default_rng(88)
    d_samples = np.vstack([rng.poisson(mu, size=100) for mu in rng.uniform(5.0, 30.0, size=15)]).astype(np.float64)
    ip = np.zeros(15)
    prices = rng.uniform(3.0, 12.0, size=15)
    params = InventoryPolicyParams(lead_time_days=7, review_period_days=7, fixed_ordering_cost=2.0, min_order_qty=2, case_pack_size=2)
    grid = build_candidate_grid(d_samples, ip, ip, prices, params, max_candidates_per_sku=7)
    unc_sp = sum(float(grid.spends[i][int(np.argmin(grid.expected_costs[i]))]) for i in range(15))

    # Increasing budget must NOT worsen exact unrounded optimal cost (mip_rel_gap=0.0)
    prev_cost = np.inf
    for frac in (0.0, 0.25, 0.50, 0.75, 1.0, 1.25):
        b = unc_sp * frac
        r = solve_milp_highs(grid, budget=b, mip_rel_gap=0.0, compute_diagnostics=False)
        assert r["is_feasible"] is True
        raw_cost = sum(float(grid.expected_costs[i][r["selected_k"][i]]) for i in range(15))
        raw_spend = sum(float(grid.spends[i][r["selected_k"][i]]) for i in range(15))
        assert raw_spend <= b + 1e-6
        assert raw_cost <= prev_cost + 1e-7
        prev_cost = raw_cost

    # Adding stricter fill-rate constraint must NOT improve exact optimal cost
    r_loose = solve_milp_highs(grid, budget=unc_sp * 0.85, min_portfolio_fill_rate=0.60, mip_rel_gap=0.0, compute_diagnostics=False)
    r_strict = solve_milp_highs(grid, budget=unc_sp * 0.85, min_portfolio_fill_rate=0.90, mip_rel_gap=0.0, compute_diagnostics=False)
    assert r_loose["is_feasible"] and r_strict["is_feasible"]
    assert r_strict["expected_relevant_cost_exact"] >= r_loose["expected_relevant_cost_exact"] - 1e-7


def test_zero_demand_and_zero_budget_optimizer_and_unconstrained_separation():
    grid_z = build_candidate_grid(np.zeros((3, 20)), np.zeros(3), np.zeros(3), np.array([5.0, 6.0, 7.0]), InventoryPolicyParams())
    comp_z = compare_allocation_methods(grid_z, budget=0.0)
    assert comp_z["methods"]["milp_highs"]["is_feasible"] is True
    assert comp_z["methods"]["milp_highs"]["expected_relevant_cost"] == 0.0
    assert comp_z["zero_procurement_explanation"] is not None

    # Unconstrained exceeding budget MUST be flagged reference_only & user_constraints_satisfied=False
    grid_p = build_candidate_grid(np.full((3, 20), 10.0), np.zeros(3), np.zeros(3), np.array([10.0, 10.0, 10.0]), InventoryPolicyParams())
    comp_p = compare_allocation_methods(grid_p, budget=10.0)
    unc = comp_p["methods"]["unconstrained"]
    assert unc["is_reference_only"] is True
    assert unc["user_constraints_satisfied"] is False
    assert unc["additional_funding_required"] > 0.0
    assert "budget" in unc["relaxed_constraints"]


@pytest.mark.requires_m5_artifacts
def test_verified_live_chrome_optimizer_fixtures_and_api_diagnostics():
    client = TestClient(app)

    # 1. Budget $0, no min fill -> $1747.72, spend $0, fill 57.56%
    r0 = client.post("/api/optimize", json={"store_filter": "CA_1", "n_skus": 25, "case_pack_size": 2, "min_order_qty": 2, "budget": 0})
    assert r0.status_code == 200
    d0 = r0.json()
    m0 = d0["methods"]["milp_highs"]
    assert m0["is_feasible"] is True
    assert m0["expected_relevant_cost"] == pytest.approx(1747.72, abs=0.02)
    assert m0["budget_utilized"] == pytest.approx(0.0, abs=0.01)
    assert m0["expected_fill_rate"] == pytest.approx(0.5756, abs=0.0005)
    assert d0["zero_procurement_explanation"] is not None
    assert d0["methods"]["unconstrained"]["user_constraints_satisfied"] is False

    # 2. Budget $25, no min fill -> $1739.82, spend $23.10, fill 57.89%
    r25 = client.post("/api/optimize", json={"store_filter": "CA_1", "n_skus": 25, "case_pack_size": 2, "min_order_qty": 2, "budget": 25})
    assert r25.status_code == 200
    m25 = r25.json()["methods"]["milp_highs"]
    assert m25["is_feasible"] is True
    assert m25["expected_relevant_cost"] == pytest.approx(1739.82, abs=0.02)
    assert m25["budget_utilized"] == pytest.approx(23.10, abs=0.02)
    assert m25["expected_fill_rate"] == pytest.approx(0.5789, abs=0.0005)

    # 3. Budget $25, min fill 95% -> infeasible with diagnostics!
    ri = client.post("/api/optimize", json={"store_filter": "CA_1", "n_skus": 25, "case_pack_size": 2, "min_order_qty": 2, "budget": 25, "min_fill_rate_pct": 95})
    assert ri.status_code == 200
    di = ri.json()
    assert di["methods"]["milp_highs"]["is_feasible"] is False
    assert di["infeasibility_diagnostics"] is not None
    assert di["infeasibility_diagnostics"]["infeasibility_class"] == "proven_infeasible_on_grid"
    assert di["infeasibility_diagnostics"]["min_required_budget_for_requested_fill"] is not None
    assert di["infeasibility_diagnostics"]["min_required_budget_for_requested_fill"] > 25.0

    # 4. Budget $1500, no min fill -> $1146.65, spend $1499.79, fill 73.25%
    r1500 = client.post("/api/optimize", json={"store_filter": "CA_1", "n_skus": 25, "case_pack_size": 2, "min_order_qty": 2, "budget": 1500})
    assert r1500.status_code == 200
    m1500 = r1500.json()["methods"]["milp_highs"]
    assert m1500["is_feasible"] is True
    assert m1500["expected_relevant_cost"] == pytest.approx(1146.65, abs=0.02)
    assert m1500["budget_utilized"] == pytest.approx(1499.79, abs=0.02)
    assert m1500["expected_fill_rate"] == pytest.approx(0.7325, abs=0.0005)

    # Contradictory min_fill_rate vs min_fill_rate_pct rejected cleanly with 422
    rb = client.post("/api/optimize", json={"store_filter": "CA_1", "n_skus": 25, "budget": 100, "min_fill_rate": 0.5, "min_fill_rate_pct": 90})
    assert rb.status_code == 422

    # Presets endpoint works cleanly
    rp = client.get("/api/optimize/presets")
    assert rp.status_code == 200
    assert len(rp.json()["presets"]) == 7


def test_daily_conservation_full_ledger_audit_backorder_and_lost_sales():
    for mode in ("lost_sales", "backorder"):
        params = InventoryPolicyParams(mode=mode, lead_time_days=2, review_period_days=3, fixed_ordering_cost=2.0, warm_up_days=2)
        demand = np.array([3.0, 5.0, 0.0, 8.0, 2.0, 1.0, 6.0, 4.0, 0.0, 3.0])
        res = simulate_single_sku(
            demand=demand,
            retail_price=8.0,
            params=params,
            order_fn=lambda t, oh, oo, bo, pos: max(0.0, 12.0 - pos),
            initial_on_hand=4.0,
        )
        for row in res["ledger"]:
            rec = row["receipts_scheduled"] + row["receipts_same_day"]
            assert row["closing_on_hand"] >= -1e-9
            assert row["closing_on_order"] >= -1e-9
            assert row["inventory_position_post"] == pytest.approx(
                row["closing_on_hand"] + row["closing_on_order"] - row["closing_backorder"], abs=1e-5
            )
            assert row["closing_on_order"] == pytest.approx(
                row["opening_on_order"] + row["order_qty"] - rec, abs=1e-5
            )
            if mode == "lost_sales":
                assert row["demand"] == pytest.approx(row["fulfilled_immediate"] + row["lost_sales"], abs=1e-5)
                assert row["closing_on_hand"] == pytest.approx(
                    row["opening_on_hand"] + rec - row["fulfilled_immediate"], abs=1e-5
                )
            else:
                assert row["closing_on_hand"] == pytest.approx(
                    row["opening_on_hand"] + rec - row["fulfilled_backorder"] - row["fulfilled_immediate"], abs=1e-5
                )
                assert row["closing_backorder"] == pytest.approx(
                    row["opening_backorder"] + row["demand"] - row["fulfilled_backorder"] - row["fulfilled_immediate"], abs=1e-5
                )


def test_review010_regression_guards():
    # 1. Binary bound rejection: [2, -1] sums to 1 and is integer but MUST be rejected!
    grid = build_candidate_grid(np.full((1, 10), 5.0), np.zeros(1), np.zeros(1), np.array([10.0]), InventoryPolicyParams(), max_candidates_per_sku=2)
    assert len(grid.quantities[0]) == 2
    ok, _, errs = _validate_milp_incumbent(np.array([2.0, -1.0]), [0], grid)
    assert ok is False
    assert "binary_bound_violation" in errs

    # 2. Per-SKU opening stock exceeding sku_max_capacity MUST be flagged infeasible
    grid_cap = build_candidate_grid(
        np.array([[5.0, 5.0], [2.0, 2.0]]),
        np.array([20.0, 10.0]),  # SKU 0 already exceeds cap=12, SKU 1 has adequate stock!
        np.array([20.0, 10.0]),
        np.array([5.0, 5.0]),
        InventoryPolicyParams(min_order_qty=2, case_pack_size=2),
        sku_max_capacity=np.array([12.0, 20.0]),
    )
    res_cap = solve_milp_highs(grid_cap, budget=500.0)
    assert res_cap["is_feasible"] is False
    assert "existing_sku_stock_exceeds_capacity" in res_cap["violated_constraints"]
    assert res_cap["infeasibility_diagnostics"]["infeasibility_class"] == "existing_sku_stock_exceeds_capacity"
    # Adequate stock SKUs MUST NOT be misclassified as MOQ/capacity blocked!
    diag = diagnose_infeasibility(grid_cap, budget=500.0)
    assert diag["skus_zero_only_on_grid_with_demand"] == 0
    assert diag["skus_zero_only_adequate_stock"] == 2

    # 3. MonteCarloRequest rejects variable_delay=True when L+delta+3 pushes P > 28
    client = TestClient(app)
    r_bad_mc = client.post("/api/monte-carlo", json={
        "store_id": "CA_1", "item_id": "FOODS_3_090", "lead_time_days": 20, "review_period_days": 7, "variable_delay": True,
    })
    assert r_bad_mc.status_code == 422

    # 4. Exact empirical CVaR95 handles ties and fractional tail mass properly
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("mc_audit_mod", Path("scripts/run_phase6d_mc_audit.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    # n=30, alpha=0.95 => tail_mass = 1.5 => worst (100) + 0.5 * 2nd worst (50) divided by 1.5 = 83.33
    vals = [1.0] * 28 + [50.0, 100.0]
    assert mod._cvar95(vals) == pytest.approx((100.0 + 0.5 * 50.0) / 1.5, abs=0.01)

    # 5. Overlapping moving-block bootstrap uses T - L + 1 = 106 windows for T=112, L=7
    spec2 = importlib.util.spec_from_file_location("attr_mod", Path("scripts/run_phase6d_attribution.py"))
    mod2 = importlib.util.module_from_spec(spec2)
    assert spec2 and spec2.loader
    spec2.loader.exec_module(mod2)
    ci_out = mod2._paired_block_ci(np.arange(112, dtype=float), np.zeros(112), block_len=7, n_boot=200, seed=7)
    assert ci_out["block_scheme"] == "overlapping_moving_block"
    assert ci_out["n_overlapping_windows"] == 106
    assert ci_out["n_draws_per_replicate"] == 16
