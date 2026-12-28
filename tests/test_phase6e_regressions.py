"""Phase 6E regression tests: Shapley axioms, Fold 4 calibration isolation, API endpoints & zero raw JSON defaults."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from optidemand.inventory.lab_server import app


def test_shapley_efficiency_and_baseline_reconciliation():
    p = Path("artifacts/benchmarks/phase6d_policy_attribution.json")
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    cubes = d["shapley_attribution"]
    for cname in ("headline_cube", "eoq_cube_within_rss", "order_fee_interaction_cube"):
        c = cubes[cname]
        assert c["efficiency_verified"] is True
        s = sum(c["shapley_values_dollars"].values())
        assert abs(s - c["total_delta_dollars"]) <= 0.05
    br = d["baseline_reconciliation"]
    assert br["phase6a_reduction_pct"] == -47.15
    assert br["phase6d_reduction_pct"] == -44.52


def test_fold4_calibration_isolation_and_phase6b_exact_match():
    p = Path("artifacts/benchmarks/phase6e_ltd_calibration.json")
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    # Strict pre-Fold-4 calibration boundary (Fold 4 starts at d_1886!)
    assert d["calibration_fit_details"]["pool_window_d"][1] <= 1829
    assert d["calibration_fit_details"]["calibration_target_window_d"][1] <= 1885
    # Baseline block bootstrap MUST match immutable phase6b_monte_carlo.json exactly!
    v = d["baseline_verification_vs_phase6b"]
    assert v["p10_p90_cov_diff"] == 0.0
    assert v["p90_cov_diff"] == 0.0
    assert v["width_diff"] == 0.0


def test_phase6e_api_endpoints_and_no_default_raw_json_pre_blocks():
    client = TestClient(app)

    # Overview includes Phase 6E payloads and separates app commit
    ov = client.get("/api/overview")
    assert ov.status_code == 200
    ovj = ov.json()
    assert "app_meta" in ovj and "current_app_commit" in ovj["app_meta"]
    assert ovj["phase6e_ltd_calibration"] is not None

    # Allowlisted JSON download + 404 on unknown / traversal attempts
    assert client.get("/api/download/phase6d_attribution").status_code == 200
    assert client.get("/api/download/phase6e_ltd_calibration").status_code == 200
    assert client.get("/api/download/dataset_reconciliation").status_code == 200
    assert client.get("/api/download/../../pyproject.toml").status_code == 404
    assert client.get("/api/download/unknown_report").status_code == 404

    # Progress endpoint
    pg = client.get("/api/full-scale-progress")
    assert pg.status_code == 200
    assert "progress" in pg.json()

    # Enriched Product Planner response with structured adjustments & binding constraint
    sp = client.post("/api/sku-plan", json={
        "store_id": "CA_1", "item_id": "FOODS_3_090", "min_order_qty": 10, "case_pack_size": 6,
    })
    assert sp.status_code == 200
    pl = sp.json()["plan"]
    assert pl["binding_service_constraint"] in ("fill_rate", "cycle_service_level", "tied", "cycle_service_level_only")
    assert "after_moq_qty" in pl["adjustments"] and "after_case_pack_qty" in pl["adjustments"]

    # Capacity-binding test: max_storage_capacity == current_inventory forces order=0,
    # so shortage_prob_after_order MUST equal shortage_prob_without_order (NOT optimistic pre-cap value!)
    sp_cap = client.post("/api/sku-plan", json={
        "store_id": "CA_1", "item_id": "FOODS_3_090", "current_inventory": 25.0, "outstanding_orders": 0.0,
        "max_storage_capacity": 25.0,
    })
    assert sp_cap.status_code == 200
    pc = sp_cap.json()["plan"]
    assert pc["capacity_clamped"] is True
    assert pc["recommended_order_qty"] == 0.0
    assert pc["shortage_prob_after_order"] == pc["shortage_prob_without_order"]
    assert pc["shortage_prob_after_order"] > pc["shortage_prob_after_order_pre_cap"]

    # HTML contains NO <pre> outside <details>
    html = client.get("/").text
    stripped = re.sub(r"<details\b.*?</details>", "", html, flags=re.S | re.I)
    assert "<pre" not in stripped.lower(), "Found raw <pre> block outside collapsible <details>!"


def test_conformal_quantile_exact_order_statistic_and_non_crossing():
    import importlib.util

    import numpy as np

    spec = importlib.util.spec_from_file_location("ltd_cal_mod", Path("scripts/run_phase6e_ltd_calibration.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    # n=9, alpha=0.20 => (n+1)*(1-alpha) = 10*0.8 = 8.0 => 1-based rank 8 => 0-based index 7 => value 8.0
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    assert mod._conformal_quantile(scores, 0.20) == 8.0
    # n=10, alpha=0.10 => ceil(11*0.9) = ceil(9.9) = 10 => max element 10.0
    scores10 = np.arange(1.0, 11.0)
    assert mod._conformal_quantile(scores10, 0.10) == 10.0
    # n=10, alpha=0.05 => ceil(11*0.95) = 11 >= 10 => max element 10.0
    assert mod._conformal_quantile(scores10, 0.05) == 10.0

    # Crossing repair enforces P10 <= P50 <= P90 <= P95
    p10, p50, p90, p95, n_cross = mod._enforce_non_crossing(
        np.array([10.0]), np.array([8.0]), np.array([7.0]), np.array([6.0])
    )
    assert n_cross == 1
    assert p10[0] <= p50[0] <= p90[0] <= p95[0]


def test_shapley_synthetic_symmetry_null_and_efficiency():
    import importlib.util

    spec = importlib.util.spec_from_file_location("attr_mod_s", Path("scripts/run_phase6d_attribution.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    # Player 0 and Player 1 symmetric (+10 each, +5 synergy); Player 2 null (0 effect)
    v = {
        (0, 0, 0): 0.0,
        (1, 0, 0): 10.0,
        (0, 1, 0): 10.0,
        (0, 0, 1): 0.0,
        (1, 1, 0): 25.0,
        (1, 0, 1): 10.0,
        (0, 1, 1): 10.0,
        (1, 1, 1): 25.0,
    }
    res = mod._exact_shapley_3(v, ("A", "B", "Null"))
    assert res["shapley_values_dollars"]["A"] == 12.5
    assert res["shapley_values_dollars"]["B"] == 12.5
    assert res["shapley_values_dollars"]["Null"] == 0.0
    assert res["shapley_sum_dollars"] == 25.0
