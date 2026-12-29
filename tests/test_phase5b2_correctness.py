"""Checkpoint 5B.2: Leading SKU, strict_model/strict_horizon, multi-version isolation & independent numerical audit."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from optidemand.api.app import create_app
from optidemand.api.settings import APISettings
from optidemand.evaluation.metrics import compute_point_metrics, interval_coverage
from optidemand.inventory.config import (
    InventoryPolicyParams,
    apply_order_constraints,
    derive_sku_costs,
)
from optidemand.inventory.policies import compute_protection_days
from optidemand.inventory.simulator import simulate_single_sku

SAMPLE_CSV = Path("samples/custom_retail_sample.csv")


def _make_settings(tmp_path: Path) -> APISettings:
    db_file = tmp_path / "p5b2.db"
    return APISettings(
        environment="test",
        database_url=f"sqlite:///{db_file.as_posix()}",
        storage_dir=tmp_path / "storage",
        enable_dispatcher=False,
        auto_migrate=True,
        job_os_headroom_gb=0.1,
        job_default_worker_rss_gb=0.2,
        job_min_free_disk_gb=0.05,
        job_poll_interval_sec=0.1,
    )


def _write_csv(path: Path, rows: list[dict]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_default_leading_sku_volume_and_explicit_north_fixture(tmp_path: Path):
    """Part 1.1: Default resolves to STORE_SOUTH/ACME_SKU_001 (1,455), NOT alphabetical North (1,256).

    Also preserves explicit STORE_NORTH/ACME_SKU_001 regression: 138 -> cap 30 (on-hand 10) -> 20.
    """
    with TestClient(create_app(_make_settings(tmp_path))) as cl:
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "Sample Volume Leader"},
        )
        assert up.status_code == 201, up.text
        ds_id = up.json()["id"]

        # Train default 14d models
        tr = cl.post(
            f"/api/v1/datasets/{ds_id}/train",
            json={
                "models": ["seasonal_naive_7", "moving_average_28", "seasonal_tsb_7", "lgbm_tweedie"],
                "horizon_days": 14,
                "validation_days": 14,
                "num_boost_round": 80,
                "seed": 42,
                "run_async": False,
            },
        )
        assert tr.status_code == 200, tr.text

        # Confirm raw totals independently from CSV (no app code!)
        raw_df = pd.read_csv(SAMPLE_CSV)
        totals = raw_df.groupby(["store_id", "item_id"])["units_sold"].sum().sort_values(ascending=False)
        assert (totals.index[0]) == ("STORE_SOUTH", "ACME_SKU_001")
        assert int(totals.iloc[0]) == 1455
        assert int(totals.loc[("STORE_NORTH", "ACME_SKU_001")]) == 1256

        # 1. Forecasting default series -> STORE_SOUTH / ACME_SKU_001
        ser = cl.get(f"/api/v1/datasets/{ds_id}/series")
        assert ser.status_code == 200
        assert ser.json()["sku_meta"]["store_id"] == "STORE_SOUTH"
        assert ser.json()["sku_meta"]["item_id"] == "ACME_SKU_001"
        assert ser.json()["sku_meta"]["total_quantity"] == pytest.approx(1455.0)

        # 2. Inventory default recommend -> STORE_SOUTH / ACME_SKU_001
        rec_def = cl.post(f"/api/v1/datasets/{ds_id}/inventory/recommend", json={})
        assert rec_def.status_code == 200, rec_def.text
        rd = rec_def.json()
        assert rd["store_id"] == "STORE_SOUTH"
        assert rd["item_id"] == "ACME_SKU_001"
        assert rd["selection_rule"] == "highest_observed_volume_tiebreak_store_item"
        assert "calculation_steps" in rd["plan"]
        steps_s = rd["plan"]["calculation_steps"]
        assert steps_s["observed_total_volume"] == pytest.approx(1455.0)
        assert steps_s["target_order_up_to"] == pytest.approx(
            steps_s["expected_protection_demand"] + steps_s["safety_stock"], abs=0.02
        )
        assert steps_s["preliminary_order_qty"] > 100.0
        assert steps_s["after_capacity_qty"] == pytest.approx(rd["plan"]["recommended_order_qty"])

        # 3. Monte Carlo default -> STORE_SOUTH / ACME_SKU_001
        mc_def = cl.post(f"/api/v1/datasets/{ds_id}/inventory/monte-carlo", json={"n_paths": 40})
        assert mc_def.status_code == 200, mc_def.text
        assert mc_def.json()["store_id"] == "STORE_SOUTH"
        assert mc_def.json()["item_id"] == "ACME_SKU_001"
        assert mc_def.json()["selection_rule"] == "highest_observed_volume_tiebreak_store_item"

        # 4. Explicit STORE_NORTH / ACME_SKU_001 fixture: 138 -> cap=30 (on_hand=10) -> 20
        rec_n = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/recommend",
            json={
                "store_id": "STORE_NORTH",
                "item_id": "ACME_SKU_001",
                "current_inventory": 10,
                "outstanding_orders": 0,
            },
        )
        assert rec_n.status_code == 200, rec_n.text
        assert rec_n.json()["store_id"] == "STORE_NORTH"
        assert rec_n.json()["selection_rule"] == "explicit_selection"
        assert rec_n.json()["plan"]["recommended_order_qty"] == pytest.approx(138.0)

        rec_n_cap = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/recommend",
            json={
                "store_id": "STORE_NORTH",
                "item_id": "ACME_SKU_001",
                "current_inventory": 10,
                "outstanding_orders": 0,
                "params": {"max_storage_capacity": 30},
            },
        )
        assert rec_n_cap.status_code == 200, rec_n_cap.text
        rc = rec_n_cap.json()
        assert rc["plan"]["recommended_order_qty"] == pytest.approx(20.0)
        assert rc["plan"]["capacity_clamped"] is True
        assert "max_storage_capacity" in rc["plan"]["calculation_steps"]["binding_constraints"]


def test_deterministic_tie_breaking_and_zero_demand_series(tmp_path: Path):
    """Zero-demand ties resolve deterministically to (store_id ASC, item_id ASC) regardless of CSV row order."""
    csv_path = tmp_path / "ties.csv"
    rows = []
    for dt in pd.date_range("2025-02-01", periods=10, freq="D"):
        for store, item in (("STORE_Z", "SKU_1"), ("STORE_A", "SKU_9"), ("STORE_A", "SKU_2")):
            rows.append({
                "date": dt.date().isoformat(),
                "store_id": store,
                "item_id": item,
                "units_sold": 0,
                "unit_price": 5.0,
            })
    _write_csv(csv_path, rows)

    with TestClient(create_app(_make_settings(tmp_path))) as cl:
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("ties.csv", csv_path.read_bytes(), "text/csv")},
            data={"name": "Zero Ties"},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]
        assert cl.get(f"/api/v1/datasets/{ds_id}/series").json()["sku_meta"]["store_id"] == "STORE_A"
        assert cl.get(f"/api/v1/datasets/{ds_id}/series").json()["sku_meta"]["item_id"] == "SKU_2"
        rec = cl.post(f"/api/v1/datasets/{ds_id}/inventory/recommend", json={}).json()
        assert (rec["store_id"], rec["item_id"]) == ("STORE_A", "SKU_2")


def test_strict_model_and_strict_horizon_contract(tmp_path: Path):
    """Part 1.2: Verify strict_model, strict_horizon, fallback, and extension distinctions."""
    with TestClient(create_app(_make_settings(tmp_path))) as cl:
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "Strict Mode Check"},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]

        # No trained model exists yet: strict_model=True rejects 422, False falls back to SN7
        r_no_strict = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/recommend",
            json={"model_name": "lgbm_tweedie", "strict_model": True},
        )
        assert r_no_strict.status_code == 422
        assert r_no_strict.json()["error"]["code"] == "model_not_available"

        r_no_fb = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/recommend",
            json={"model_name": "lgbm_tweedie", "strict_model": False},
        )
        assert r_no_fb.status_code == 200
        assert r_no_fb.json()["fallback_used"] is True
        assert r_no_fb.json()["model_used"] == "seasonal_naive_7"

        # Train 14d LightGBM only
        tr = cl.post(
            f"/api/v1/datasets/{ds_id}/train",
            json={"models": ["lgbm_tweedie"], "horizon_days": 14, "validation_days": 14, "num_boost_round": 20},
        )
        assert tr.status_code == 200

        # Untrained model with strict_model=True -> 422
        r_untr = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/recommend",
            json={"model_name": "croston_sba", "strict_model": True, "strict_horizon": False},
        )
        assert r_untr.status_code == 422

        # Trained model, P=20 > 14 with strict_horizon=True -> 422 horizon_not_trained
        r_sh = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/recommend",
            json={
                "model_name": "lgbm_tweedie",
                "strict_model": False,
                "strict_horizon": True,
                "params": {"lead_time_days": 14, "review_period_days": 7},
            },
        )
        assert r_sh.status_code == 422
        assert r_sh.json()["error"]["code"] == "horizon_not_trained"

        # Same P=20 with strict_horizon=False -> succeeds with explicit tail extrapolation disclosure
        r_ext = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/recommend",
            json={
                "model_name": "lgbm_tweedie",
                "strict_model": True,
                "strict_horizon": False,
                "params": {"lead_time_days": 14, "review_period_days": 7},
            },
        )
        assert r_ext.status_code == 200
        fm = r_ext.json()["forecast_metadata"]
        assert fm["model_used"] == "lgbm_tweedie"
        assert fm["extrapolated_days"] > 0
        assert fm["interval_calibration_applicable"] is False
        assert fm["forecast_provenance"] == "saved_model_with_tail_extrapolation"

        # Forecasts endpoint emits explicit dates[] & model_artifact_id
        fc = cl.get(
            f"/api/v1/datasets/{ds_id}/forecasts",
            params={"model_name": "lgbm_tweedie", "horizon_days": 14, "limit": 1},
        )
        assert fc.status_code == 200
        fd = fc.json()
        assert len(fd["dates"]) == 14
        assert fd["model_artifact_id"] is not None
        assert fd["forecast_origin_date"] == "2025-06-09"
        assert fd["dates"][0] == "2025-06-10"
        assert fd["dates"][-1] == "2025-06-23"


def test_independent_hand_calculable_metrics_and_inventory_audit(tmp_path: Path):
    """Part 1.6: Hand-calculated reference values (zero app helpers used to compute expected answers)."""
    # 1. Point & interval metrics on y=[0, 2, 4, 6], yhat=[1, 1, 5, 5]
    # abs errs = [1, 1, 1, 1] -> MAE = 1.0, RMSE = 1.0, sum|e|/sum|y| = 4/12 = 1/3, bias = mean(yhat - y) = 0.0
    y = np.array([0.0, 2.0, 4.0, 6.0])
    yhat = np.array([1.0, 1.0, 5.0, 5.0])
    m = compute_point_metrics(y, yhat)
    assert math.isclose(m["mae"], 1.0, abs_tol=1e-9)
    assert math.isclose(m["rmse"], 1.0, abs_tol=1e-9)
    assert math.isclose(m["wmape"], 4.0 / 12.0, abs_tol=1e-5)
    assert math.isclose(m["bias"], 0.0, abs_tol=1e-9)

    # Quantile coverage: lo=[0,3,3,4], hi=[1,5,5,7] covers indices 0,2,3 -> 3/4 = 0.75
    cov = interval_coverage(y, np.array([0.0, 3.0, 3.0, 4.0]), np.array([1.0, 5.0, 5.0, 7.0]))
    assert math.isclose(cov, 0.75, abs_tol=1e-9)

    # 2. Protection period P = R + max(L - 1, 0)
    assert compute_protection_days(0, 1) == 1
    assert compute_protection_days(1, 1) == 1
    assert compute_protection_days(7, 7) == 13
    assert compute_protection_days(14, 7) == 20

    # 3. Hand-calculated SKU unit cost, holding, ordering & lost-sales penalty
    # retail=$20.00, gross_margin=0.25 -> unit_cost=$15.00, unit_margin=$5.00
    # annual_holding_rate=0.365 -> daily holding=$15.00 * 0.365 / 365 = $0.015/unit/day
    # lost_margin_multiplier=2.0 -> lost penalty=$5.00 * 2.0 = $10.00/unit
    p = InventoryPolicyParams(
        mode="lost_sales",
        lead_time_days=0,
        review_period_days=1,
        assumed_gross_margin=0.25,
        annual_holding_rate=0.365,
        fixed_ordering_cost=5.0,
        lost_margin_multiplier=2.0,
        min_order_qty=10,
        case_pack_size=4,
        max_storage_capacity=20.0,
    )
    costs = derive_sku_costs(np.array([20.0]), p)
    assert math.isclose(float(costs.unit_cost[0]), 15.0, abs_tol=1e-9)
    assert math.isclose(float(costs.holding_per_day[0]), 0.015, abs_tol=1e-9)
    assert math.isclose(float(costs.lost_sale_penalty[0]), 10.0, abs_tol=1e-9)

    # Order constraints: raw=5, on_hand=8, on_order=2 -> MOQ bumps 5->10 -> case pack 4 bumps 10->12 -> cap 20 clamps 12->10 (8+2+10=20)
    # Wait: 10 is NOT multiple of 4, so floor(10/4)*4 = 8; 8 < MOQ=10 -> 0!
    constrained_block = apply_order_constraints(
        np.array([5.0]), np.array([8.0]), np.array([2.0]), np.array([0.0]), p
    )
    assert math.isclose(float(constrained_block[0]), 0.0, abs_tol=1e-9)

    # If cap=22, room=12 -> MOQ 10 -> case pack 12 fits exactly!
    p_cap22 = InventoryPolicyParams(**{**p.__dict__, "max_storage_capacity": 22.0})
    constrained_ok = apply_order_constraints(
        np.array([5.0]), np.array([8.0]), np.array([2.0]), np.array([0.0]), p_cap22
    )
    assert math.isclose(float(constrained_ok[0]), 12.0, abs_tol=1e-9)

    # 4. Single-SKU lost-sales conservation & exact cost hand-check:
    # Days: demand=[4, 10], initial_on_hand=6, zero orders.
    # Day 0: open=6, demand=4, fulfilled=4, lost=0, close=2, hold=2*0.015=0.03
    # Day 1: open=2, demand=10, fulfilled=2, lost=8, close=0, hold=0, shortage=8*10.0=80.0
    # Total relevant cost = 80.03
    sim_ls = simulate_single_sku(
        demand=np.array([4.0, 10.0]),
        retail_price=20.0,
        params=InventoryPolicyParams(**{**p.__dict__, "mode": "lost_sales"}),
        initial_on_hand=6.0,
        order_fn=lambda *_: 0.0,
    )
    assert math.isclose(sim_ls["metrics"]["total_demand"], 14.0, abs_tol=1e-9)
    assert math.isclose(sim_ls["metrics"]["fulfilled_immediate"], 6.0, abs_tol=1e-9)
    assert math.isclose(sim_ls["metrics"]["lost_sales"], 8.0, abs_tol=1e-9)
    assert math.isclose(sim_ls["metrics"]["holding_cost"], 0.03, abs_tol=1e-9)
    assert math.isclose(sim_ls["metrics"]["stockout_cost"], 80.0, abs_tol=1e-9)
    assert math.isclose(sim_ls["metrics"]["total_relevant_cost"], 80.03, abs_tol=1e-9)

    # 5. Backorder mode conservation check with same demand/initial stock:
    sim_bo = simulate_single_sku(
        demand=np.array([4.0, 10.0]),
        retail_price=20.0,
        params=InventoryPolicyParams(**{**p.__dict__, "mode": "backorder"}),
        initial_on_hand=6.0,
        order_fn=lambda *_: 0.0,
    )
    assert math.isclose(sim_bo["metrics"]["ending_backorder"], 8.0, abs_tol=1e-9)
    assert math.isclose(sim_bo["metrics"]["fulfilled_immediate"], 6.0, abs_tol=1e-9)

    # 6. EDA hand-check via API: 4 calendar days, day 3 missing, quantities [0, 4, (gap), 8]
    # Total = 12, observed-row mean = 12/3 = 4.0, calendar-span avg daily = 12/4 = 3.0, zero_sales_pct = 1/3*100 = 33.33%, coverage = 3/4*100 = 75.0%
    csv_eda = tmp_path / "hand_eda.csv"
    _write_csv(csv_eda, [
        {"date": "2025-03-01", "store_id": "S1", "item_id": "I1", "units_sold": 0, "unit_price": 10.0},
        {"date": "2025-03-02", "store_id": "S1", "item_id": "I1", "units_sold": 4, "unit_price": 10.0},
        {"date": "2025-03-04", "store_id": "S1", "item_id": "I1", "units_sold": 8, "unit_price": 10.0},
    ])
    with TestClient(create_app(_make_settings(tmp_path))) as cl:
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("hand_eda.csv", csv_eda.read_bytes(), "text/csv")},
            data={"name": "Hand EDA"},
        )
        assert up.status_code == 201
        eda = cl.get(f"/api/v1/datasets/{up.json()['id']}/eda").json()
        assert eda["total_quantity"] == pytest.approx(12.0)
        assert eda["mean_quantity"] == pytest.approx(4.0)
        assert eda["avg_daily_total_quantity"] == pytest.approx(3.0)
        assert eda["zero_sales_pct"] == pytest.approx(33.33, abs=0.01)
        assert eda["data_coverage_pct"] == pytest.approx(75.0, abs=0.01)
        assert eda["missing_calendar_dates_in_span"] == 1


def test_edge_cases_and_infeasible_bounds(tmp_path: Path):
    """Edge cases: negative quantity, single-day series, missing price, infeasible budget/capacity/MOQ."""
    # Negative quantity rejected or flagged
    neg_csv = tmp_path / "neg.csv"
    _write_csv(neg_csv, [
        {"date": "2025-01-01", "store_id": "S1", "item_id": "I1", "units_sold": -5, "unit_price": 10.0},
    ])
    one_csv = tmp_path / "one.csv"
    _write_csv(one_csv, [
        {"date": "2025-01-01", "store_id": "S1", "item_id": "I1", "units_sold": 7.5},
    ])
    with TestClient(create_app(_make_settings(tmp_path))) as cl:
        r_neg = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("neg.csv", neg_csv.read_bytes(), "text/csv")},
            data={"name": "Neg"},
        )
        assert r_neg.status_code in (400, 422)

        r_one = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("one.csv", one_csv.read_bytes(), "text/csv")},
            data={"name": "Single Fractional"},
        )
        assert r_one.status_code == 201
        ds_id = r_one.json()["id"]
        assert r_one.json()["latest_version"]["validation_report"]["optional_columns_present"]["price"] is False

        # Missing price uses default_retail_price cleanly
        rec = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/recommend",
            json={"params": {"default_retail_price": 18.5}},
        )
        assert rec.status_code == 200
        assert rec.json()["retail_price_used"] == pytest.approx(18.5)

        # Zero capacity with positive opening stock -> infeasible optimizer & 409 on actionable export
        opt_cap = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/optimize",
            json={"budget": 100.0, "total_capacity": 0.0, "initial_days_of_supply": 5.0},
        )
        assert opt_cap.status_code == 200
        od = opt_cap.json()
        assert od["solution_available"] is False
        assert od["actionable_export_allowed"] is False
        ex_act = cl.get(f"/api/v1/exports/{od['result_id']}?fmt=csv&mode=actionable")
        assert ex_act.status_code == 409
        ex_diag = cl.get(f"/api/v1/exports/{od['result_id']}?fmt=csv&mode=diagnostic")
        assert ex_diag.status_code == 200
        assert "DIAGNOSTIC_NOT_ACTIONABLE" in ex_diag.text
