"""Phase 7G: Runtime correctness, contract consistency, mapping parity, horizon & job parity tests."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from optidemand.api.app import create_app
from optidemand.api.repositories.experiments import ExperimentRepository
from optidemand.api.repositories.jobs import JobRepository
from optidemand.api.services.ingestion import ingest_and_validate_file
from optidemand.api.services.worker import execute_job
from optidemand.api.settings import APISettings

SAMPLE_CSV = Path("samples/custom_retail_sample.csv")


def _make_settings(tmp_path: Path, **overrides) -> APISettings:
    db_file = tmp_path / "p7g.db"
    cfg = dict(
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
    cfg.update(overrides)
    return APISettings(**cfg)


def _build_synthetic_retail_csv(path: Path) -> Path:
    """Brand-new non-M5 synthetic retail dataset testing:
    - multiple stores sharing item_id (SKU_ALPHA, SKU_BETA, SKU_ZERO, SKU_SHORT)
    - missing calendar dates (NOT zero sales)
    - duplicate (store_id, item_id, date) rows
    - invalid & negative & null prices
    - all-zero intermittent series and short-history cold-start item
    - extra unmapped column (`supplier_note`)
    """
    rng = np.random.default_rng(2026)
    dates = pd.date_range("2025-01-01", periods=90, freq="D")
    rows: list[dict] = []
    for store, region, mult in (("EAST_01", "EAST", 1.0), ("WEST_02", "WEST", 1.4)):
        for dt_i, dt in enumerate(dates):
            # Intentional missing calendar date gap on days 20..21 for SKU_ALPHA only
            if not (store == "EAST_01" and dt_i in (20, 21)):
                q = max(0, int(round((8.0 + 3.0 * np.sin(2 * np.pi * dt_i / 7.0)) * mult + rng.normal(0, 1.5))))
                pr = 12.50 if store == "EAST_01" else 14.00
                if dt_i == 5:
                    pr = -2.0  # invalid non-positive price
                elif dt_i == 6:
                    pr = np.nan  # null price
                rows.append({
                    "date": dt.date().isoformat(), "store_id": store, "item_id": "SKU_ALPHA",
                    "units_sold": q, "unit_price": pr, "promo_flag": int(dt_i % 14 == 0),
                    "holiday_flag": int(dt_i in (0, 45)), "category": "DAIRY", "region": region,
                    "supplier_note": "keep_ignored",
                })
            # SKU_BETA (shared item_id across stores)
            rows.append({
                "date": dt.date().isoformat(), "store_id": store, "item_id": "SKU_BETA",
                "units_sold": max(0, int(rng.poisson(3.0 * mult))),
                "unit_price": 7.25, "promo_flag": 0, "holiday_flag": 0,
                "category": "SNACKS", "region": region, "supplier_note": "ok",
            })
            # All-zero series
            rows.append({
                "date": dt.date().isoformat(), "store_id": store, "item_id": "SKU_ZERO",
                "units_sold": 0, "unit_price": 5.0, "promo_flag": 0, "holiday_flag": 0,
                "category": "CLEARANCE", "region": region, "supplier_note": "zero",
            })
            # Short-history SKU must cover all 21 evaluation days for strict simulation.
            if dt_i >= 69:
                rows.append({
                    "date": dt.date().isoformat(), "store_id": store, "item_id": "SKU_SHORT",
                    "units_sold": 2, "unit_price": 9.0, "promo_flag": 0, "holiday_flag": 0,
                    "category": "LAUNCH", "region": region, "supplier_note": "new",
                })
    # Duplicate row on EAST_01 / SKU_ALPHA / day 10
    dup = dict(rows[10])
    dup["units_sold"] = 3
    rows.append(dup)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_default_vs_explicit_column_mapping_parity_and_exclusion(tmp_path: Path):
    """Issue 1: Default upload auto-detects canonical optional columns matching explicit schema mapping."""
    schema = json.loads(Path("samples/custom_dataset_schema.json").read_text(encoding="utf-8"))
    with TestClient(create_app(_make_settings(tmp_path))) as cl:
        # 1. Default upload (no column_mapping_json)
        r_def = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "Default Map"},
        )
        assert r_def.status_code == 201
        d_def = r_def.json()
        vr_def = d_def["latest_version"]["validation_report"]
        assert vr_def["mapping_source"] == "default_auto_detect"
        assert vr_def["optional_columns_present"] == {
            "price": True, "promo": True, "holiday": True, "category": True, "region": True,
        }
        assert vr_def["detected_optional_columns"]["price"] == "unit_price"
        assert vr_def["detected_optional_columns"]["region"] == "region"
        assert "feature_usage_disclosure" in vr_def

        # 2. Explicit upload using schema's default_column_mapping
        r_exp = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={
                "name": "Explicit Map",
                "column_mapping_json": json.dumps(schema["default_column_mapping"]),
            },
        )
        assert r_exp.status_code == 201
        d_exp = r_exp.json()
        assert d_def["latest_version"]["parquet_sha256"] == d_exp["latest_version"]["parquet_sha256"]
        assert d_def["latest_version"]["column_mapping"] == d_exp["latest_version"]["column_mapping"]

        # 3. Exact reproduced optimization parity: budget=250, max_skus=12
        opt_def = cl.post(f"/api/v1/datasets/{d_def['id']}/inventory/optimize", json={"budget": 250.0, "max_skus": 12})
        opt_exp = cl.post(f"/api/v1/datasets/{d_exp['id']}/inventory/optimize", json={"budget": 250.0, "max_skus": 12})
        assert opt_def.status_code == 200 and opt_exp.status_code == 200
        m_def = opt_def.json()["optimization"]["methods"]["milp_highs"]
        m_exp = opt_exp.json()["optimization"]["methods"]["milp_highs"]
        assert m_def["expected_relevant_cost"] == m_exp["expected_relevant_cost"]
        assert m_def["budget_utilized"] == m_exp["budget_utilized"]
        assert opt_def.json()["recommendations"][0]["category"] != "GENERAL"
        assert opt_def.json()["recommendations"] == opt_exp.json()["recommendations"]
        # Confirm BUG FIX: feasible optimization returns REAL non-zero selected_q orders, NOT all zeros!
        assert opt_def.json()["solution_available"] is True
        assert sum(r["order_qty"] for r in opt_def.json()["recommendations"]) > 0.0
        assert opt_def.json()["diagnostics"]["independent_verification_passed"] is True

        # 4. Intentional exclusion via explicit {"price": null} differs from omitted mapping
        r_excl = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "Exclude Price", "column_mapping_json": json.dumps({"price": None})},
        )
        assert r_excl.status_code == 201
        vr_excl = r_excl.json()["latest_version"]["validation_report"]
        assert vr_excl["optional_columns_present"]["price"] is False
        assert vr_excl["explicitly_excluded_columns"] == ["price"]
        assert "unit_price" in vr_excl["unmapped_file_columns"]
        # Other omitted optional columns were still auto-detected!
        assert vr_excl["optional_columns_present"]["category"] is True
        assert vr_excl["optional_columns_present"]["region"] is True


def test_infeasible_optimization_blocking_and_diagnostic_export(tmp_path: Path):
    """Issue 2: Infeasible plans never emit fake recommendations & block actionable CSV exports."""
    with TestClient(create_app(_make_settings(tmp_path))) as cl:
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "Inf Test"},
        )
        ds_id = up.json()["id"]

        # Case A: Legitimate zero-order feasible plan (budget=0, NO min_fill_rate_pct)
        r_zero_ok = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/optimize",
            json={"budget": 0.0, "min_fill_rate_pct": None, "initial_days_of_supply": 7.0, "max_skus": 12},
        )
        assert r_zero_ok.status_code == 200
        zo = r_zero_ok.json()
        assert zo["solution_available"] is True
        assert zo["is_zero_order_plan"] is True
        assert zo["actionable_export_allowed"] is True
        assert len(zo["recommendations"]) == 12
        assert all(r["order_qty"] == 0.0 for r in zo["recommendations"])
        assert cl.get(f"/api/v1/exports/{zo['result_id']}?fmt=csv").status_code == 200

        # Case B: Reproduced infeasible (budget=0, min_fill_rate_pct=95, initial_days_of_supply=0)
        r_inf = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/optimize",
            json={"budget": 0.0, "min_fill_rate_pct": 95.0, "initial_days_of_supply": 0.0, "max_skus": 12},
        )
        assert r_inf.status_code == 200
        inf = r_inf.json()
        assert inf["solution_available"] is False
        assert inf["is_zero_order_plan"] is False
        assert inf["actionable_export_allowed"] is False
        assert inf["recommendations"] == []
        assert inf["diagnostics"]["infeasibility_class"] in (
            "proven_infeasible_on_grid", "grid_limited_infeasible",
        )
        # Actionable CSV MUST be blocked (HTTP 409); diagnostic CSV explicitly labelled!
        exp_block = cl.get(f"/api/v1/exports/{inf['result_id']}?fmt=csv")
        assert exp_block.status_code == 409 and exp_block.json()["error"]["code"] == "optimization_infeasible"
        exp_diag = cl.get(f"/api/v1/exports/{inf['result_id']}?fmt=csv&mode=diagnostic")
        assert exp_diag.status_code == 200
        assert "DIAGNOSTIC_NOT_ACTIONABLE" in exp_diag.text
        assert "DIAGNOSTIC.csv" in exp_diag.headers.get("Content-Disposition", "")

        # Case C: total_capacity=0 with positive existing inventory
        r_cap = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/optimize",
            json={"budget": 500.0, "total_capacity": 0.0, "initial_days_of_supply": 7.0, "max_skus": 12},
        )
        assert r_cap.status_code == 200
        cap = r_cap.json()
        assert cap["solution_available"] is False
        assert cap["recommendations"] == []
        assert cap["diagnostics"]["infeasibility_class"] == "existing_stock_exceeds_capacity"
        assert cap["diagnostics"]["capacity_excess_units"] > 0.0
        assert cl.get(f"/api/v1/exports/{cap['result_id']}?fmt=csv").status_code == 409


def test_forecast_horizon_integrity_and_simulation_consistency(tmp_path: Path):
    """Issues 3 & 4: Honest horizon extension disclosure, strict_horizon/strict_model, aligned defaults."""
    with TestClient(create_app(_make_settings(tmp_path))) as cl:
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "Horizon Test"},
        )
        ds_id = up.json()["id"]

        # Train with defaults (horizon_days=14, validation_days=14)
        tr = cl.post(f"/api/v1/datasets/{ds_id}/train", json={"num_boost_round": 25})
        assert tr.status_code == 200
        assert "ranking_note" in tr.json() and "feature_usage_disclosure" in tr.json()

        # 14d forecast -> direct, NOT fallback, intervals calibrated on all 14 days
        fc14 = cl.get(f"/api/v1/datasets/{ds_id}/forecasts", params={"model_name": "xgb_tweedie", "horizon_days": 14})
        assert fc14.status_code == 200
        j14 = fc14.json()
        assert j14["fallback_used"] is False
        assert j14["trained_horizon_days"] == 14
        assert j14["directly_predicted_days"] == 14
        assert j14["extrapolated_days"] == 0
        assert j14["interval_calibration_applicable"] is True
        assert all(v is not None for v in j14["series"][0]["p90"])

        # 28d forecast after 14d training -> honest extrapolation disclosure & null tail intervals!
        fc28 = cl.get(f"/api/v1/datasets/{ds_id}/forecasts", params={"model_name": "xgb_tweedie", "horizon_days": 28})
        assert fc28.status_code == 200
        j28 = fc28.json()
        assert j28["fallback_used"] is True
        assert j28["trained_horizon_days"] == 14
        assert j28["directly_predicted_days"] == 14
        assert j28["extrapolated_days"] == 14
        assert j28["extension_method"] == "periodic_7d_tail_repeat"
        assert j28["interval_calibration_applicable"] is False
        assert all(v is not None for v in j28["series"][0]["p90"][:14])
        assert all(v is None for v in j28["series"][0]["p90"][14:])

        # strict_horizon=true rejects 28d request with HTTP 422
        fc28_strict = cl.get(
            f"/api/v1/datasets/{ds_id}/forecasts",
            params={"model_name": "xgb_tweedie", "horizon_days": 28, "strict_horizon": True},
        )
        assert fc28_strict.status_code == 422
        assert fc28_strict.json()["error"]["code"] == "horizon_not_trained"

        # Nonexistent store/item filter returns 404 (not silent empty list)
        assert cl.get(f"/api/v1/datasets/{ds_id}/forecasts", params={"store_id": "NO_SUCH_STORE"}).status_code == 404

        # Default simulation (eval_days=14) aligns seamlessly with default training (validation_days=14)!
        sim_def = cl.post(f"/api/v1/datasets/{ds_id}/inventory/simulate", json={"model_name": "xgb_tweedie"})
        assert sim_def.status_code == 200
        sd = sim_def.json()
        assert sd["eval_days"] == 14
        assert sd["model_requested"] == "xgb_tweedie"
        assert sd["model_used"] == "xgb_tweedie_oof_val"
        assert sd["fallback_used"] is False
        assert sd["fallback_reason"] is None
        assert len(sd["supported_evaluation_windows"]) >= 1

        # 21d simulation falls back honestly with reason + supported_evaluation_windows
        sim_21 = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/simulate",
            json={"model_name": "xgb_tweedie", "eval_days": 21},
        )
        assert sim_21.status_code == 200
        s21 = sim_21.json()
        assert s21["fallback_used"] is True and s21["model_used"] == "moving_average_28_causal"
        assert s21["fallback_reason"] and "21d" in s21["fallback_reason"]

        # strict_model=true on 21d rejects HTTP 422 cleanly
        sim_21_strict = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/simulate",
            json={"model_name": "xgb_tweedie", "eval_days": 21, "strict_model": True},
        )
        assert sim_21_strict.status_code == 422
        assert sim_21_strict.json()["error"]["code"] == "model_window_unavailable"


def test_strict_validation_capabilities_and_hints(tmp_path: Path):
    """Issues 5 & 8: extra='forbid', actionable field hints, duplicate models, NaN rejection, /capabilities."""
    with TestClient(create_app(_make_settings(tmp_path))) as cl:
        cap = cl.get("/api/v1/capabilities")
        assert cap.status_code == 200
        cj = cap.json()
        assert cj["defaults"]["simulate_eval_days"] == 14
        assert cj["defaults"]["train_validation_days"] == 14
        assert cj["upload_limits"]["max_upload_bytes"] == 0  # Local uploads have no fixed byte ceiling.
        assert "xgb_tweedie" in cj["supported_models"]
        assert "lgbm_tweedie" in cj["supported_models"]

        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "Val Test"},
        )
        ds_id = up.json()["id"]

        # Unknown field `min_fill_rate` rejected with 422 + actionable hint pointing to `min_fill_rate_pct`
        r_bad = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/optimize",
            json={"budget": 250.0, "min_fill_rate": 0.95},
        )
        assert r_bad.status_code == 422
        assert "min_fill_rate_pct" in r_bad.json()["error"]["message"]

        # Duplicate models rejected
        r_dup = cl.post(
            f"/api/v1/datasets/{ds_id}/train",
            json={"models": ["seasonal_naive_7", "seasonal_naive_7"]},
        )
        assert r_dup.status_code == 422

        # Unknown nested job payload field rejected
        r_jbad = cl.post(
            "/api/v1/jobs",
            json={"job_type": "full_workflow", "dataset_id": ds_id, "payload": {"min_fill_rate": 0.95}},
        )
        assert r_jbad.status_code == 422
        assert r_jbad.json()["error"]["code"] == "invalid_job_payload"
        assert "min_fill_rate_pct" in r_jbad.json()["error"]["message"]

        # Invalid percent > 100 rejected
        r_pct = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/optimize",
            json={"budget": 250.0, "min_fill_rate_pct": 105.0},
        )
        assert r_pct.status_code == 422

        # Unsupported model rejected in backtest
        r_bt = cl.post(
            f"/api/v1/datasets/{ds_id}/backtest",
            json={"models": ["not_a_real_model"]},
        )
        assert r_bt.status_code == 422


def test_direct_vs_background_full_workflow_parity_and_independent_dataset(tmp_path: Path):
    """Issues 6, 7 & 10: Direct vs background full_workflow parity + brand-new synthetic retail dataset audit."""
    synth_csv = _build_synthetic_retail_csv(tmp_path / "synth_retail.csv")
    s_cfg = _make_settings(tmp_path, enable_dispatcher=False)
    app = create_app(s_cfg)
    with TestClient(app) as cl:
        # Upload synthetic dataset with multi-store shared item_ids, gaps, duplicates, bad prices, all-zero, short item
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("synth_retail.csv", synth_csv.read_bytes(), "text/csv")},
            data={"name": "Independent Synth Retail"},
        )
        assert up.status_code == 201
        vr = up.json()["latest_version"]["validation_report"]
        ds_id = up.json()["id"]
        assert vr["unique_stores_count"] == 2
        assert vr["unique_items_count"] == 4
        assert vr["unique_series_count"] == 8
        assert vr["missing_calendar_dates_in_span"] == 2
        assert vr["duplicate_key_rows_aggregated"] == 2
        assert vr["null_price_rows"] == 2
        assert vr["invalid_or_nonpositive_price_rows"] == 2
        assert "supplier_note" in vr["unmapped_file_columns"]

        # Verify EDA surfaces preserved region labels
        eda = cl.get(f"/api/v1/datasets/{ds_id}/eda").json()
        assert eda["regions"] == ["EAST", "WEST"]
        assert sorted(eda["categories"]) == ["CLEARANCE", "DAIRY", "LAUNCH", "SNACKS"]

        # Version 2 keeps Version 1 immutable & separate
        up_v2 = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "Independent Synth Retail", "dataset_id": ds_id},
        )
        assert up_v2.status_code == 201 and up_v2.json()["current_version"] == 2
        vers = cl.get(f"/api/v1/datasets/{ds_id}/versions").json()
        assert len(vers) == 2 and vers[0]["parquet_sha256"] != vers[1]["parquet_sha256"]

        # Run DIRECT synchronous pipeline on v1 with explicit aligned 21d horizon & validation
        shared_models = ["seasonal_naive_7", "moving_average_28", "seasonal_tsb_7", "lgbm_tweedie"]
        tr_dir = cl.post(
            f"/api/v1/datasets/{ds_id}/train",
            json={"version": 1, "models": shared_models, "horizon_days": 21, "validation_days": 21, "seed": 77, "num_boost_round": 25},
        )
        assert tr_dir.status_code == 200
        best_m = tr_dir.json()["best_model_by_rmse"]
        sim_dir = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/simulate",
            json={"version": 1, "model_name": best_m, "eval_days": 21, "initial_days_of_supply": 10.0, "strict_model": True},
        )
        assert sim_dir.status_code == 200
        assert sim_dir.json()["fallback_used"] is False
        opt_dir = cl.post(
            f"/api/v1/datasets/{ds_id}/inventory/optimize",
            json={"version": 1, "model_name": best_m, "budget": 300.0, "min_fill_rate_pct": 60.0, "max_skus": 8, "initial_days_of_supply": 5.0},
        )
        assert opt_dir.status_code == 200

        # Run BACKGROUND full_workflow on SAME v1 with IDENTICAL config
        job_resp = cl.post(
            "/api/v1/jobs",
            json={
                "job_type": "full_workflow",
                "dataset_id": ds_id,
                "dataset_version": 1,
                "idempotency_key": "p7g-parity-1",
                "payload": {
                    "models": shared_models,
                    "horizon_days": 21,
                    "validation_days": 21,
                    "eval_days": 21,
                    "seed": 77,
                    "num_boost_round": 25,
                    "budget": 300.0,
                    "min_fill_rate_pct": 60.0,
                    "max_skus": 8,
                    "initial_days_of_supply_sim": 10.0,
                    "initial_days_of_supply_opt": 5.0,
                    "strict_model": True,
                },
            },
        )
        assert job_resp.status_code == 202
        jid = job_resp.json()["id"]
        db = app.state.session_factory()
        try:
            clm = JobRepository(db).claim_next_queued_job(lease_sec=60)
            assert clm is not None and clm[0].id == jid
            tok = clm[1]
        finally:
            db.close()
        assert execute_job(
            job_id=jid, worker_token=tok, database_url=s_cfg.database_url,
            storage_dir=s_cfg.storage_dir, lease_sec=60, environment="test",
        ) == 0

        res_bg = cl.get(f"/api/v1/jobs/{jid}/result").json()["summary"]
        assert res_bg["train"]["best_model_by_rmse"] == best_m
        assert res_bg["simulate"]["eval_days"] == 21
        assert res_bg["simulate"]["fallback_used"] is False
        assert res_bg["simulate"]["policies"]["ss_policy"]["total_relevant_cost"] == sim_dir.json()["policies"]["ss_policy"]["total_relevant_cost"]
        assert res_bg["optimize"]["solution_available"] == opt_dir.json()["solution_available"]
        assert res_bg["optimize"]["recommendations"] == opt_dir.json()["recommendations"]
        assert res_bg["effective_config"]["eval_days"] == 21
        assert res_bg["effective_config"]["min_fill_rate_pct"] == 60.0

        # Idempotent replay returns 200 with same job id; mismatched payload returns 409!
        rep = cl.post(
            "/api/v1/jobs",
            json={
                "job_type": "full_workflow",
                "dataset_id": ds_id,
                "dataset_version": 1,
                "idempotency_key": "p7g-parity-1",
                "payload": {
                    "models": shared_models, "horizon_days": 21, "validation_days": 21, "eval_days": 21,
                    "seed": 77, "num_boost_round": 25, "budget": 300.0, "min_fill_rate_pct": 60.0,
                    "max_skus": 8, "initial_days_of_supply_sim": 10.0, "initial_days_of_supply_opt": 5.0,
                    "strict_model": True,
                },
            },
        )
        assert rep.status_code == 200 and rep.json()["id"] == jid
        conf = cl.post(
            "/api/v1/jobs",
            json={
                "job_type": "full_workflow", "dataset_id": ds_id, "dataset_version": 1,
                "idempotency_key": "p7g-parity-1", "payload": {"budget": 999.0},
            },
        )
        assert conf.status_code == 409

    # Keep unused imports referenced cleanly
    _ = (time, pytest, ExperimentRepository, ingest_and_validate_file)


def test_review021_hardening_and_edge_cases(tmp_path: Path):
    """Cover every Review 021 HIGH/MEDIUM/LOW item and missing regression case."""
    from types import SimpleNamespace

    from optidemand.api.schemas.inventory import CustomInventoryParams
    from optidemand.api.services.forecasting import train_and_evaluate_custom_models
    from optidemand.api.services.inventory import _verify_allocation

    # 1. _verify_allocation rejects missing, mismatched, out-of-range chosen_k and quantity mismatch
    grid = SimpleNamespace(
        n_skus=1,
        quantities=[np.array([0.0, 4.0])],
        expected_shortages=[np.array([5.0, 0.5])],
        expected_demands=np.array([10.0]),
        on_hand_plus_order=np.array([0.0]),
    )
    ok_none, e_none = _verify_allocation(
        chosen_q=np.array([4.0]), chosen_k=None, grid=grid, unit_costs=np.array([1.0]),
        budget=10.0, total_capacity=None, min_fill_rate=0.9, params=CustomInventoryParams(),
    )
    assert not ok_none and "missing_or_mismatched_candidate_indices" in e_none
    ok_oor, e_oor = _verify_allocation(
        chosen_q=np.array([4.0]), chosen_k=[99], grid=grid, unit_costs=np.array([1.0]),
        budget=10.0, total_capacity=None, min_fill_rate=0.9, params=CustomInventoryParams(),
    )
    assert not ok_oor and "sku_0_candidate_index_out_of_range" in e_oor
    ok_mis, e_mis = _verify_allocation(
        chosen_q=np.array([0.0]), chosen_k=[1], grid=grid, unit_costs=np.array([1.0]),
        budget=10.0, total_capacity=None, min_fill_rate=0.9, params=CustomInventoryParams(),
    )
    assert not ok_mis and "sku_0_quantity_candidate_mismatch" in e_mis
    ok_bool, e_bool = _verify_allocation(
        chosen_q=np.array([4.0]), chosen_k=[True], grid=grid, unit_costs=np.array([1.0]),
        budget=10.0, total_capacity=None, min_fill_rate=0.9, params=CustomInventoryParams(),
    )
    assert not ok_bool and "sku_0_invalid_candidate_index_type" in e_bool
    ok_fill, e_fill = _verify_allocation(
        chosen_q=np.array([0.0]), chosen_k=[0], grid=grid, unit_costs=np.array([1.0]),
        budget=10.0, total_capacity=None, min_fill_rate=0.9, params=CustomInventoryParams(),
    )
    assert not ok_fill and any("fill_below_minimum" in x for x in e_fill)

    # 2. Sparse/empty validation window returns skipped_empty_validation (never crashes np.quantile)
    sp_df = pd.DataFrame({
        "date": pd.to_datetime([f"2025-01-{d:02d}" for d in range(1, 21)] + ["2025-02-15"]),
        "store_id": "S1", "item_id": "I1", "quantity": np.full(21, 3.0),
        "price": 5.0, "promo": 0, "holiday": 0, "category": "C", "region": "R",
    })
    sp_pq = tmp_path / "sparse.parquet"
    sp_df.to_parquet(sp_pq, index=False)
    # Create a gap at the tail by monkeypatching active_wide inside a small check via load_custom_panel
    import optidemand.api.services.forecasting as fc_mod

    orig_load = fc_mod.load_custom_panel

    def _masked_tail_load(path, default_price=10.0):
        p = orig_load(path, default_price)
        p.active_wide[:, -7:] = False
        return p

    fc_mod.load_custom_panel = _masked_tail_load
    try:
        sp_out = train_and_evaluate_custom_models(
            sp_pq, tmp_path / "sp_models", requested_models=["seasonal_naive_7"], horizon_days=7, validation_days=7
        )
    finally:
        fc_mod.load_custom_panel = orig_load
    assert sp_out["model_results"][0]["status"] == "skipped_empty_validation"

    s_cfg = _make_settings(tmp_path, enable_dispatcher=False)
    app = create_app(s_cfg)
    with TestClient(app) as cl:
        # 3. OpenAPI exposes unambiguous request-level discriminated union for all 6 job_type branches
        spec = cl.get("/openapi.json").json()
        js_req = spec["components"]["schemas"]["JobSubmitRequest"]
        assert "oneOf" in js_req and len(js_req["oneOf"]) == 6
        assert js_req["discriminator"]["propertyName"] == "job_type"
        expected_types = {"feature_build", "train_models", "inventory_simulate", "monte_carlo", "optimize_budget", "full_workflow"}
        assert set(js_req["discriminator"]["mapping"].keys()) == expected_types
        for jt, ref in js_req["discriminator"]["mapping"].items():
            bname = ref.split("/")[-1]
            branch = spec["components"]["schemas"][bname]
            assert branch["properties"]["job_type"]["enum"] == [jt]
            assert branch["properties"]["payload"]["$ref"].endswith(f"/JobPayload_{jt}")

        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "Review021"},
        )
        ds_id = up.json()["id"]

        # 4. Legacy optimization result lacking solution_available/actionable_export_allowed MUST fail closed (409)!
        dbl = app.state.session_factory()
        try:
            leg = ExperimentRepository(dbl).create_result(
                owner_id="local", dataset_id=ds_id, dataset_version=1,
                result_type="budget_optimization",
                summary={"recommendations": [{"store_id": "S1", "item_id": "I1", "order_qty": 0.0}]},
            )
            leg_id = leg.id
        finally:
            dbl.close()
        assert cl.get(f"/api/v1/exports/{leg_id}?fmt=csv").status_code == 409
        leg_diag = cl.get(f"/api/v1/exports/{leg_id}?fmt=csv&mode=diagnostic")
        assert leg_diag.status_code == 200 and "DIAGNOSTIC_NOT_ACTIONABLE" in leg_diag.text

        # 5. Missing forecast artifact under strict_horizon=True (strict_model=False) -> HTTP 422!
        fc_miss = cl.get(
            f"/api/v1/datasets/{ds_id}/forecasts",
            params={"model_name": "lgbm_tweedie", "horizon_days": 14, "strict_horizon": True, "strict_model": False},
        )
        assert fc_miss.status_code == 422 and fc_miss.json()["error"]["code"] == "horizon_not_trained"

        # 6. Full workflow with horizon_days=3 & omitted eval_days rejected cleanly (422)
        bad_hw = cl.post(
            "/api/v1/jobs",
            json={"job_type": "full_workflow", "dataset_id": ds_id, "payload": {"horizon_days": 3, "validation_days": 14}},
        )
        assert bad_hw.status_code == 422

        # 7. Short 3-day trained forecast reports `periodic_3d_tail_repeat` honestly
        tr3 = cl.post(
            f"/api/v1/datasets/{ds_id}/train",
            json={"models": ["seasonal_naive_7"], "horizon_days": 3, "validation_days": 7},
        )
        assert tr3.status_code == 200
        fc10 = cl.get(
            f"/api/v1/datasets/{ds_id}/forecasts",
            params={"model_name": "seasonal_naive_7", "horizon_days": 10},
        ).json()
        assert fc10["extension_method"] == "periodic_3d_tail_repeat"
        assert "3 predicted day(s)" in fc10["fallback_reason"]

        # 8. Unequal horizon_days=7, validation_days=14 in full_workflow aligns cleanly & discloses boundary padding!
        jf = cl.post(
            "/api/v1/jobs",
            json={
                "job_type": "full_workflow",
                "dataset_id": ds_id,
                "dataset_version": 1,
                "payload": {
                    "models": ["seasonal_naive_7", "moving_average_28"],
                    "horizon_days": 7,
                    "validation_days": 14,
                    "budget": 200.0,
                    "max_skus": 12,
                    "strict_model": True,
                },
            },
        )
        assert jf.status_code == 202
        dbj = app.state.session_factory()
        try:
            clm = JobRepository(dbj).claim_next_queued_job(lease_sec=60)
            assert clm is not None
            jid, tok = clm[0].id, clm[1]
        finally:
            dbj.close()
        assert execute_job(
            job_id=jid, worker_token=tok, database_url=s_cfg.database_url,
            storage_dir=s_cfg.storage_dir, lease_sec=60, environment="test",
        ) == 0
        rs_un = cl.get(f"/api/v1/jobs/{jid}/result").json()["summary"]
        assert rs_un["simulate"]["eval_days"] == 7
        assert rs_un["simulate"]["fallback_used"] is False
        assert rs_un["simulate"]["prediction_boundary_padded"] is True
        assert rs_un["simulate"]["prediction_boundary_max_padded_days"] > 0
        assert rs_un["simulate"]["prediction_boundary_extension_method"] == "repeat_final_day"
        assert rs_un["simulate"]["prediction_boundary_note"]
        assert rs_un["simulate"]["eval_start_date"] and rs_un["simulate"]["eval_end_date"]

        # An unregistered array cannot supply a published direct forecast (no ModelArtifact row)
        # MUST report interval_calibration_applicable=False
        up_nrq = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "NoRQ"},
        )
        ds_nrq = up_nrq.json()["id"]
        vdir_sn = app.state.storage.dataset_version_dir("local", ds_nrq, 1)
        sn_mdir = vdir_sn / "models"
        sn_mdir.mkdir(parents=True, exist_ok=True)
        np.save(sn_mdir / "forecast_last_value_naive.npy", np.full((12, 7), 4.0, dtype=np.float32))
        fc_no_rq = cl.get(
            f"/api/v1/datasets/{ds_nrq}/forecasts",
            params={"model_name": "last_value_naive", "horizon_days": 7},
        ).json()
        assert fc_no_rq["fallback_used"] is True and fc_no_rq["model_artifact_id"] is None
        assert fc_no_rq["interval_calibration_applicable"] is False
        assert fc_no_rq["intervals_source"] == "unavailable_for_fallback"

        # 9. Timeout without incumbent -> solution_available=False, recommendations=[], export 409
        import optidemand.api.services.inventory as inv_mod

        orig_cmp = inv_mod.compare_allocation_methods

        def _timeout_stub(*_a, **_kw):
            return {
                "n_skus": 12, "budget": 100.0, "total_capacity": None, "min_portfolio_fill_rate": None,
                "best_feasible_methods": [], "has_tie_for_best_feasible": False, "zero_procurement_explanation": None,
                "infeasibility_diagnostics": None, "budget_tradeoff_curve": None,
                "methods": {"milp_highs": {"status": "timeout_no_solution", "is_feasible": False, "violated_constraints": []}},
                "raw_results": {"milp_highs": {"status": "timeout_no_solution", "is_feasible": False, "selected_q": None, "selected_k": None}},
            }

        inv_mod.compare_allocation_methods = _timeout_stub
        try:
            rt = cl.post(f"/api/v1/datasets/{ds_id}/inventory/optimize", json={"budget": 100.0, "max_skus": 12})
        finally:
            inv_mod.compare_allocation_methods = orig_cmp
        assert rt.status_code == 200
        rj = rt.json()
        assert rj["solution_available"] is False and rj["feasibility_status"] == "timeout_no_incumbent"
        assert rj["recommendations"] == [] and rj["actionable_export_allowed"] is False
        assert cl.get(f"/api/v1/exports/{rj['result_id']}?fmt=csv").status_code == 409

