"""Phase 7F: Comprehensive unit, security, migration, job-lifecycle, concurrency & custom E2E API tests."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from optidemand.api.app import create_app
from optidemand.api.db.base import Base, utc_now
from optidemand.api.db.models import Job
from optidemand.api.db.session import (
    create_db_engine,
    run_alembic_migrations,
)
from optidemand.api.errors import APIError
from optidemand.api.repositories.jobs import JobRepository
from optidemand.api.security import neutralize_csv_cell, sanitize_filename, validate_safe_id
from optidemand.api.services.storage import IsolatedStorage
from optidemand.api.settings import APISettings
from optidemand.forecasting.baselines import seasonal_naive_7

SAMPLE_CSV = Path("samples/custom_retail_sample.csv")


def _make_settings(tmp_path: Path, **overrides) -> APISettings:
    db_file = tmp_path / "test_api.db"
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


def test_security_helpers_and_path_traversal(tmp_path: Path):
    assert validate_safe_id("ds_abc-123") == "ds_abc-123"
    for bad in ("../etc", "a/b", "CON", "nul", "bad space", ""):
        with pytest.raises(APIError):
            validate_safe_id(bad)

    assert sanitize_filename("../../evil\\CON.csv") == "file_CON.csv"
    assert neutralize_csv_cell("=SUM(A1:A2)") == "'=SUM(A1:A2)"
    assert neutralize_csv_cell("  +cmd|'/C calc'!A0") == "'  +cmd|'/C calc'!A0"
    assert neutralize_csv_cell("\t@evil") == "'\t@evil"
    assert neutralize_csv_cell(-12.34) == -12.34  # Numeric preserved!
    assert neutralize_csv_cell("ACME_SKU_001") == "ACME_SKU_001"

    st = IsolatedStorage(tmp_path / "iso")
    with pytest.raises(APIError):
        st.resolve_safe("../outside.json")
    with pytest.raises(APIError):
        st.resolve_safe("/abs/path.json")
    with pytest.raises(APIError):
        st.resolve_safe("C:\\windows\\system32")

    jf = st.job_dir("local", "job_1") / "check.json"
    sha = st.write_json_atomic(jf, {"ok": True})
    assert st.verify_sha256(st.relpath(jf), sha) is True
    jf.write_text('{"ok": false}', encoding="utf-8")
    assert st.verify_sha256(st.relpath(jf), sha) is False


def test_alembic_upgrade_downgrade_and_postgres_ddl(tmp_path: Path):
    db_file = tmp_path / "mig.db"
    eng = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    run_alembic_migrations(eng, "head")
    tables = set(inspect(eng).get_table_names())
    assert {"datasets", "dataset_versions", "experiments", "model_artifacts", "jobs", "job_events", "results"} <= tables

    # Verify foreign_keys pragma is active on SQLite connections
    with eng.connect() as conn:
        fk_on = conn.execute(text("PRAGMA foreign_keys")).scalar_one()
        assert fk_on == 1

    # Round-trip downgrade -> upgrade
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", eng.url.render_as_string(hide_password=False).replace("%", "%%"))
    with eng.begin() as conn:
        cfg.attributes["connection"] = conn
        command.downgrade(cfg, "base")
        command.upgrade(cfg, "head")
    assert "jobs" in inspect(eng).get_table_names()
    eng.dispose()

    # Compile every ORM table against PostgreSQL dialect to verify portability
    pg = postgresql.dialect()
    for tbl in Base.metadata.sorted_tables:
        ddl = str(CreateTable(tbl).compile(dialect=pg))
        assert "CREATE TABLE" in ddl
    _ = create_engine


def test_auth_and_owner_isolation(tmp_path: Path):
    keys = json.dumps({"key-alice": "alice", "key-bob": "bob"})
    settings = _make_settings(tmp_path, api_keys_json=keys, allow_unauthenticated_local=False)
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/api/v1/datasets").status_code == 401
        assert client.get("/api/v1/datasets", headers={"X-API-Key": "wrong"}).status_code == 401
        # Spoofing X-Owner-Id must be rejected (403)
        assert client.get("/api/v1/datasets", headers={"X-API-Key": "key-alice", "X-Owner-Id": "bob"}).status_code == 403

        # Alice uploads dataset
        with SAMPLE_CSV.open("rb") as fh:
            r = client.post(
                "/api/v1/datasets/upload",
                headers={"X-API-Key": "key-alice"},
                files={"file": ("sample.csv", fh, "text/csv")},
                data={"name": "Alice Retail"},
            )
        assert r.status_code == 201
        ds_id = r.json()["id"]
        assert r.json()["owner_id"] == "alice"

        # Bob cannot see, read, or delete Alice's dataset
        assert client.get(f"/api/v1/datasets/{ds_id}", headers={"X-API-Key": "key-bob"}).status_code == 404
        assert client.get("/api/v1/datasets", headers={"X-API-Key": "key-bob"}).json()["total"] == 0
        assert client.delete(f"/api/v1/datasets/{ds_id}", headers={"X-API-Key": "key-bob"}).status_code == 404


def test_invalid_datasets_and_upload_limits(tmp_path: Path):
    settings = _make_settings(tmp_path, max_upload_bytes=10_000)
    app = create_app(settings)
    with TestClient(app) as client:
        # Unsupported extension
        r = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("bad.exe", b"mz...", "application/octet-stream")},
            data={"name": "Bad"},
        )
        assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_format"

        # Fake Parquet magic bytes
        r = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("fake.parquet", b"not-a-parquet-file-at-all", "application/octet-stream")},
            data={"name": "FakePQ"},
        )
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_parquet"

        # Missing required columns
        r = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("missing.csv", b"a,b,c\n1,2,3\n", "text/csv")},
            data={"name": "MissingCols"},
        )
        assert r.status_code == 400 and r.json()["error"]["code"] == "missing_required_columns"

        # Exceeds max_upload_bytes (10 KB)
        big = b"date,store_id,item_id,units_sold\n" + (b"2025-01-01,S1,I1,1\n" * 600)
        r = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("big.csv", big, "text/csv")},
            data={"name": "TooBig"},
        )
        assert r.status_code == 413

        # Messy CSV with negative qty, bad date, duplicates, and missing calendar date
        messy = (
            b"dt,loc,sku,qty\n"
            b"2025-01-01,S1,I1,5\n"
            b"2025-01-01,S1,I1,2\n"      # duplicate -> summed to 7
            b"not-a-date,S1,I1,3\n"      # invalid date -> dropped
            b"2025-01-02,S1,I1,-4\n"     # negative qty -> dropped
            b"2025-01-04,S1,I1,0\n"      # missing 2025-01-03 + observed zero on Jan 4
        )
        mapping = json.dumps({"date": "dt", "store_id": "loc", "item_id": "sku", "quantity": "qty"})
        r = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("messy.csv", messy, "text/csv")},
            data={"name": "Messy", "column_mapping_json": mapping},
        )
        assert r.status_code == 201
        vr = r.json()["latest_version"]["validation_report"]
        assert vr["dropped_invalid_rows"] == 2
        assert vr["negative_quantities"] == 1
        assert vr["invalid_dates"] == 1
        assert vr["duplicate_key_rows_aggregated"] == 2
        assert vr["observed_zero_sales_rows"] == 1
        assert vr["missing_calendar_dates_in_span"] == 2  # Jan 2 & Jan 3 inside Jan 1..Jan 4!


def test_full_custom_non_m5_end_to_end_workflow_and_parity(tmp_path: Path):
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        # Health & readiness
        h = client.get("/api/v1/health")
        assert h.status_code == 200 and h.headers.get("X-Request-ID")
        rd = client.get("/api/v1/ready")
        assert rd.status_code == 200 and rd.json()["database_ok"] is True

        # Sample CSV & schema downloads
        s_csv = client.get("/api/v1/datasets/sample")
        assert s_csv.status_code == 200 and b"ACME_SKU_001" in s_csv.content
        assert client.get("/api/v1/datasets/schema").status_code == 200

        # Upload CSV v1
        with SAMPLE_CSV.open("rb") as fh:
            up = client.post(
                "/api/v1/datasets/upload",
                files={"file": ("custom_retail_sample.csv", fh, "text/csv")},
                data={"name": "Acme Custom Retail", "description": "Non-M5 E2E dataset"},
            )
        assert up.status_code == 201
        ds = up.json()
        ds_id = ds["id"]
        assert ds["data_scope"] == "custom_upload"
        assert ds["latest_version"]["validation_report"]["missing_calendar_dates_in_span"] == 2

        # Upload Parquet as v2 of the same dataset!
        df_pq = pd.read_csv(SAMPLE_CSV)
        pq_file = tmp_path / "v2.parquet"
        df_pq.to_parquet(pq_file, index=False)
        with pq_file.open("rb") as fh:
            up2 = client.post(
                "/api/v1/datasets/upload",
                files={"file": ("v2.parquet", fh, "application/octet-stream")},
                data={"name": "Acme Custom Retail", "dataset_id": ds_id},
            )
        assert up2.status_code == 201 and up2.json()["current_version"] == 2
        assert len(client.get(f"/api/v1/datasets/{ds_id}/versions").json()) == 2

        # EDA & causal features
        eda = client.get(f"/api/v1/datasets/{ds_id}/eda")
        assert eda.status_code == 200
        assert "STORE_NORTH" in eda.json()["stores"]
        feat = client.post(f"/api/v1/datasets/{ds_id}/features", json={})
        assert feat.status_code == 200
        assert "lag_28" in feat.json()["feature_columns"]

        # Train baselines + native LightGBM Tweedie booster (.lgb.txt, NO pickle!)
        tr = client.post(
            f"/api/v1/datasets/{ds_id}/train",
            json={
                "models": ["seasonal_naive_7", "moving_average_28", "seasonal_tsb_7", "lgbm_tweedie"],
                "horizon_days": 14,
                "validation_days": 14,
                "num_boost_round": 30,
            },
        )
        assert tr.status_code == 200
        tj = tr.json()
        assert tj["dataset_scope"] == "custom_upload"
        assert all(m["status"] == "trained" for m in tj["model_results"])
        lgb_entry = next(m for m in tj["model_results"] if m["model_name"] == "lgbm_tweedie")
        assert lgb_entry["artifact_format"] == "lgb_txt"

        # Parity check: seasonal_naive_7 forecast matches direct research engine call!
        f_resp = client.get(f"/api/v1/datasets/{ds_id}/forecasts?model_name=seasonal_naive_7&horizon_days=7&store_id=STORE_NORTH&item_id=ACME_SKU_001")
        assert f_resp.status_code == 200
        api_pred = np.array(f_resp.json()["series"][0]["point_forecast"])
        sub = df_pq[(df_pq["store_id"] == "STORE_NORTH") & (df_pq["item_id"] == "ACME_SKU_001")].sort_values("date")
        direct_pred = seasonal_naive_7(sub["units_sold"].to_numpy(dtype=np.float64)[None, :], horizon=7)[0]
        assert np.allclose(api_pred, np.round(direct_pred, 3), atol=1e-2)

        # Backtest, models list & calibration
        assert client.post(f"/api/v1/datasets/{ds_id}/backtest", json={"n_folds": 2, "horizon_days": 7}).status_code == 200
        assert len(client.get(f"/api/v1/datasets/{ds_id}/models").json()) == 4
        assert client.get(f"/api/v1/datasets/{ds_id}/calibration").status_code == 200

        # Inventory recommend (incl. capacity clamp check!)
        rec = client.post(
            f"/api/v1/datasets/{ds_id}/inventory/recommend",
            json={"store_id": "STORE_NORTH", "item_id": "ACME_SKU_001", "current_inventory": 10, "params": {"max_storage_capacity": 10}},
        )
        assert rec.status_code == 200
        rp = rec.json()["plan"]
        assert rp["recommended_order_qty"] == 0.0
        assert rp["shortage_prob_after_order"] == rp["shortage_prob_without_order"]

        # Simulate, Monte Carlo, Optimize & Exports
        sim = client.post(f"/api/v1/datasets/{ds_id}/inventory/simulate", json={"eval_days": 21})
        assert sim.status_code == 200 and "ss_policy" in sim.json()["policies"]
        mc = client.post(
            f"/api/v1/datasets/{ds_id}/inventory/monte-carlo",
            json={"store_id": "STORE_NORTH", "item_id": "ACME_SKU_001", "n_paths": 30},
        )
        assert mc.status_code == 200 and "monte_carlo" in mc.json()
        opt = client.post(
            f"/api/v1/datasets/{ds_id}/inventory/optimize",
            json={"budget": 250.0, "max_skus": 12},
        )
        assert opt.status_code == 200
        opt_res_id = opt.json()["result_id"]
        exp_csv = client.get(f"/api/v1/exports/{opt_res_id}?fmt=csv")
        assert exp_csv.status_code == 200 and "ACME_SKU_001" in exp_csv.text
        assert client.get(f"/api/v1/exports/{opt_res_id}?fmt=json").status_code == 200

        # Strict separation from M5 research endpoints
        attr = client.get(f"/api/v1/datasets/{ds_id}/inventory/attribution")
        assert attr.status_code == 200 and attr.json()["status"] == "not_generated_for_custom_dataset"
        m5 = client.get("/api/v1/benchmarks/m5/summary")
        if (settings.m5_benchmarks_dir / "phase5_final_holdout_report.json").exists() or (
            settings.bundled_benchmarks_dir / "holdout_summary.json"
        ).exists():
            assert m5.status_code == 200 and m5.json()["dataset_scope"] == "m5_official_benchmark"
        else:
            assert m5.status_code == 404


def test_short_history_honest_fallback(tmp_path: Path):
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        rows = "\n".join(f"2025-01-{d:02d},S1,I1,{d}" for d in range(1, 11))
        csv_b = f"date,store_id,item_id,units_sold\n{rows}\n".encode()
        up = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("short.csv", csv_b, "text/csv")},
            data={"name": "Short10d"},
        )
        ds_id = up.json()["id"]
        tr = client.post(f"/api/v1/datasets/{ds_id}/train", json={"models": ["lgbm_tweedie", "seasonal_naive_7"], "validation_days": 7})
        assert tr.status_code == 200
        lgb_m = next(m for m in tr.json()["model_results"] if m["model_name"] == "lgbm_tweedie")
        assert lgb_m["status"] == "skipped_insufficient_history"

        # Untrained model forecast request returns honest fallback flag
        fr = client.get(f"/api/v1/datasets/{ds_id}/forecasts?model_name=lgbm_tweedie&horizon_days=7")
        assert fr.status_code == 200 and fr.json()["fallback_used"] is True and fr.json()["model_used"] == "seasonal_naive_7"


def test_job_lifecycle_idempotency_sse_cancel_pause_recovery_and_admission(tmp_path: Path):
    # 1. Start WITH live dispatcher to test real isolated subprocess execution!
    settings = _make_settings(tmp_path, enable_dispatcher=True, max_concurrent_jobs=1)
    app = create_app(settings)
    with TestClient(app) as client:
        with SAMPLE_CSV.open("rb") as fh:
            ds_id = client.post(
                "/api/v1/datasets/upload",
                files={"file": ("s.csv", fh, "text/csv")},
                data={"name": "JobsTest"},
            ).json()["id"]

        # Idempotency exact replay (202 -> 200) and conflict (409)
        j1 = client.post("/api/v1/jobs", json={"job_type": "full_workflow", "dataset_id": ds_id, "payload": {"budget": 300.0}, "idempotency_key": "k1"})
        assert j1.status_code == 202
        job_id = j1.json()["id"]
        j1_dup = client.post("/api/v1/jobs", json={"job_type": "full_workflow", "dataset_id": ds_id, "payload": {"budget": 300.0}, "idempotency_key": "k1"})
        assert j1_dup.status_code == 200 and j1_dup.json()["id"] == job_id
        j1_conf = client.post("/api/v1/jobs", json={"job_type": "full_workflow", "dataset_id": ds_id, "payload": {"budget": 999.0}, "idempotency_key": "k1"})
        assert j1_conf.status_code == 409

        # Wait for full_workflow subprocess job to complete
        deadline = time.monotonic() + 60.0
        cur = None
        while time.monotonic() < deadline:
            cur = client.get(f"/api/v1/jobs/{job_id}").json()
            if cur["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.3)
        assert cur is not None and cur["status"] == "completed", cur
        assert cur["progress_pct"] == 100.0
        assert cur["has_checkpoint"] is True
        assert cur["telemetry"] and cur["telemetry"]["peak_rss_mb"] > 0

        res = client.get(f"/api/v1/jobs/{job_id}/result")
        assert res.status_code == 200 and "optimize" in res.json()["summary"]
        logs = client.get(f"/api/v1/jobs/{job_id}/logs")
        assert logs.status_code == 200 and "completed" in logs.text

        # SSE replay with Last-Event-ID
        with client.stream("GET", f"/api/v1/jobs/{job_id}/events", headers={"Last-Event-ID": "0"}) as s_resp:
            body = "".join(s_resp.iter_text())
        assert "event: progress" in body and "event: end" in body

        # Cooperative cancel before/during execution
        jc = client.post("/api/v1/jobs", json={"job_type": "feature_build", "dataset_id": ds_id, "payload": {"_debug_step_sleep_sec": 3.0}})
        jcid = jc.json()["id"]
        time.sleep(0.15)
        assert client.post(f"/api/v1/jobs/{jcid}/cancel").status_code == 200
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            st = client.get(f"/api/v1/jobs/{jcid}").json()["status"]
            if st == "cancelled":
                break
            time.sleep(0.2)
        assert st == "cancelled"

        # Cooperative pause & resume
        jp = client.post("/api/v1/jobs", json={"job_type": "feature_build", "dataset_id": ds_id, "payload": {"_debug_step_sleep_sec": 2.5}})
        jpid = jp.json()["id"]
        time.sleep(0.15)
        assert client.post(f"/api/v1/jobs/{jpid}/pause").status_code == 200
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            st = client.get(f"/api/v1/jobs/{jpid}").json()["status"]
            if st == "paused":
                break
            time.sleep(0.2)
        assert st == "paused"
        assert client.post(f"/api/v1/jobs/{jpid}/resume").status_code == 200
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            st = client.get(f"/api/v1/jobs/{jpid}").json()["status"]
            if st in ("completed", "failed"):
                break
            time.sleep(0.2)
        assert st == "completed"

        # Concurrent requests stress test
        def _hit(_i: int) -> int:
            return client.get("/api/v1/ready").status_code

        with ThreadPoolExecutor(max_workers=6) as ex:
            codes = list(ex.map(_hit, range(12)))
        assert all(c == 200 for c in codes)

    # 2. Expired-lease crash recovery + low-RAM admission test (fresh app instance)
    tmp2 = tmp_path / "adm_test"
    tmp2.mkdir()
    s_low = _make_settings(tmp2, enable_dispatcher=False, job_default_worker_rss_gb=15.9, job_os_headroom_gb=31.9)
    app2 = create_app(s_low)
    with TestClient(app2):
        # Test expired-lease recovery directly via repository
        db = app2.state.session_factory()
        try:
            repo = JobRepository(db)
            j_exp, _ = repo.submit_job(owner_id="local", job_type="feature_build", dataset_id=None, dataset_version=None, payload={})
            row = db.get(Job, j_exp.id)
            assert row is not None
            row.status = "running"
            row.worker_token = "dead_tok"
            row.lease_expires_at = utc_now() - timedelta(seconds=30)
            db.commit()

            j_live, _ = repo.submit_job(owner_id="local", job_type="feature_build", dataset_id=None, dataset_version=None, payload={"a": 1})
            row_live = db.get(Job, j_live.id)
            assert row_live is not None
            row_live.status = "running"
            row_live.worker_token = "live_tok"
            row_live.lease_expires_at = utc_now() + timedelta(seconds=300)
            db.commit()

            recovered = repo.recover_expired_jobs(verify_checkpoint_fn=app2.state.storage.verify_sha256)
            assert recovered == 1
            db.expire_all()
            assert db.get(Job, j_exp.id).status == "failed"
            assert db.get(Job, j_live.id).status == "running"

            # Admission gate marks impossible RAM job as waiting_resources WITHOUT consuming attempts!
            j_big, _ = repo.submit_job(owner_id="local", job_type="feature_build", dataset_id=None, dataset_version=None, payload={"big": True})
            app2.state.dispatcher._dispatch_one_if_room()
            db.expire_all()
            big_row = db.get(Job, j_big.id)
            assert big_row.status == "waiting_resources"
            assert big_row.attempt_count == 0
        finally:
            db.close()


def test_review016_security_causality_and_horizon_regressions(tmp_path: Path):
    from optidemand.api.repositories.jobs import compute_job_request_hash
    from optidemand.api.services.analytics import build_custom_features
    from optidemand.api.services.forecasting import load_custom_panel, load_or_fallback_forecast

    # B1: Production MUST fail closed without API keys
    prod_s = _make_settings(tmp_path / "prod", environment="production", api_key=None, api_keys_json=None, allow_unauthenticated_local=False, allow_owner_header_in_dev=False)
    with pytest.raises(RuntimeError):
        create_app(prod_s)

    # H6: Unauthenticated non-loopback rejected in development (403), and '_' payload keys rejected even when authenticated (422)
    dev_s = _make_settings(tmp_path / "dev", environment="development", api_key="dev-secret")
    with TestClient(create_app(dev_s)) as c_dev:
        r_dbg = c_dev.post(
            "/api/v1/jobs",
            headers={"X-API-Key": "dev-secret"},
            json={"job_type": "feature_build", "payload": {"_debug_step_sleep_sec": 5}},
        )
        assert r_dbg.status_code == 422 and r_dbg.json()["error"]["code"] == "forbidden_payload_key"

    dev_unauth = _make_settings(tmp_path / "dev_u", environment="development")
    with TestClient(create_app(dev_unauth)) as c_du:
        assert c_du.get("/api/v1/datasets").status_code == 403

    # L1: max_attempts included in canonical request_hash
    assert compute_job_request_hash("feature_build", "ds1", 1, {}, max_attempts=1) != compute_job_request_hash("feature_build", "ds1", 1, {}, max_attempts=3)

    # H9 & M7: Horizon extension preserves days 1..14, and unsupported model name returns 400
    d_rows = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=20, freq="D"),
        "store_id": "S1",
        "item_id": "I1",
        "quantity": np.arange(1, 21, dtype=float),
        "price": 5.0, "promo": 0, "holiday": 0, "category": "CAT",
    })
    pq = tmp_path / "h9.parquet"
    d_rows.to_parquet(pq, index=False)
    panel = load_custom_panel(pq)
    mdir = tmp_path / "models_h9"
    mdir.mkdir()
    saved_14 = np.arange(1.0, 15.0, dtype=np.float32)[None, :]
    np.save(mdir / "forecast_seasonal_naive_7.npy", saved_14)
    ext_28, used, _ = load_or_fallback_forecast(panel, mdir, "seasonal_naive_7", horizon_days=28)
    assert used == "seasonal_naive_7"
    assert ext_28.shape == (1, 28)
    assert np.allclose(ext_28[0, :14], saved_14[0])  # Days 1..14 preserved!
    assert np.allclose(ext_28[0, 14:21], saved_14[0, 7:14])
    with pytest.raises(APIError):
        load_or_fallback_forecast(panel, mdir, "../../secret", horizon_days=7)

    # M8 & L2: Calendar-aware lag_1 and days_since_nonzero over missing date gap, unbiased zero_prop_hist
    gap_df = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-05"]),  # 2-day gap between Jan 2 and Jan 5!
        "store_id": "S1", "item_id": "I1", "quantity": [10.0, 0.0, 4.0],
        "price": 5.0, "promo": 0, "holiday": 0, "category": "CAT",
    })
    gpq = tmp_path / "gap.parquet"
    fpq = tmp_path / "gap_feat.parquet"
    gap_df.to_parquet(gpq, index=False)
    build_custom_features(gpq, fpq)
    fdf = pd.read_parquet(fpq)
    assert pd.isna(fdf.loc[2, "lag_1"])  # Jan 4 absent -> lag_1 is NaN, NOT Jan 2's 0!
    assert fdf.loc[2, "days_since_nonzero"] == 4.0  # Jan 5 - Jan 1 = 4 calendar days!
    assert abs(float(fdf.loc[1, "zero_prop_hist"]) - 0.0) < 1e-6  # Row 0 NaN excluded -> Jan 2 sees 0% zeros (only Jan 1=10)!
    assert abs(float(fdf.loc[2, "zero_prop_hist"]) - 0.5) < 1e-6  # Jan 5 sees [10, 0] -> 50% zeros!

    # B3: Stale worker cannot publish result after losing worker_token
    s_fence = _make_settings(tmp_path / "fence", enable_dispatcher=False)
    app_f = create_app(s_fence)
    with TestClient(app_f):
        db = app_f.state.session_factory()
        try:
            repo = JobRepository(db)
            jf, _ = repo.submit_job(owner_id="local", job_type="feature_build", dataset_id=None, dataset_version=None, payload={})
            claimed = repo.claim_next_queued_job(lease_sec=60)
            assert claimed is not None
            _, stale_tok = claimed
            row = db.get(Job, jf.id)
            row.worker_token = "new_owner_token"
            db.commit()
            ok = repo.publish_fenced_result_and_complete(
                job_id=jf.id, worker_token=stale_tok, result_id="res_stale", owner_id="local",
                dataset_id=None, dataset_version=None, experiment_id=None, result_type="features",
                summary_json={}, artifact_relpath="x", artifact_sha256="y", elapsed_sec=1.0,
                message="stale", telemetry={},
            )
            assert ok is False
            assert repo.get_result_id(jf.id) is None
        finally:
            db.close()


def test_review017_body_limit_date_alignment_and_fenced_models(tmp_path: Path):
    import asyncio

    from optidemand.api.db.models import Experiment, ModelArtifact
    from optidemand.api.repositories.experiments import ExperimentRepository
    from optidemand.api.schemas.inventory import CustomSimulateRequest
    from optidemand.api.services.inventory import simulate_custom_inventory
    from optidemand.api.services.worker import execute_job

    # 1. Cumulative ASGI byte limit rejects multi-chunk oversized body WITHOUT Content-Length,
    #    preserves CORS headers, and matches X-Request-ID between header and JSON body.
    s_lim = _make_settings(
        tmp_path / "lim",
        max_request_body_bytes=1200,
        cors_origins=["http://localhost:5173"],
    )
    app_lim = create_app(s_lim)

    async def _run_raw_asgi_chunks() -> tuple[int, dict[str, str], dict]:
        chunks = [b"x" * 400 for _ in range(5)]
        idx = 0
        status_out = 0
        hdrs_out: dict[str, str] = {}
        body_parts: list[bytes] = []

        async def _recv():
            nonlocal idx
            if idx < len(chunks):
                b = chunks[idx]
                idx += 1
                return {"type": "http.request", "body": b, "more_body": idx < len(chunks)}
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(msg):
            nonlocal status_out
            if msg["type"] == "http.response.start":
                status_out = msg["status"]
                for k, v in msg.get("headers", []):
                    hdrs_out[k.decode("latin-1").lower()] = v.decode("latin-1")
            elif msg["type"] == "http.response.body":
                body_parts.append(msg.get("body", b""))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/jobs",
            "raw_path": b"/api/v1/jobs",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"origin", b"http://localhost:5173"),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }
        await app_lim(scope, _recv, _send)
        return status_out, hdrs_out, json.loads(b"".join(body_parts).decode("utf-8"))

    with TestClient(app_lim):
        st, hdrs, payload = asyncio.run(_run_raw_asgi_chunks())
    assert st == 413
    assert payload["error"]["code"] == "payload_too_large"
    assert hdrs.get("access-control-allow-origin") == "http://localhost:5173"
    assert hdrs.get("x-request-id") == payload["error"]["request_id"]

    # 2. If streaming response already sent http.response.start before body exceeds limit,
    #    no duplicate http.response.start is emitted AND stream aborts loudly via _BodyTooLargeError.
    max_mw_cls = next(m.cls for m in app_lim.user_middleware if m.cls.__name__ == "_MaxBodyBytesMiddleware")
    start_events = 0

    async def _streaming_downstream(_scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        while True:
            msg = await receive()
            if not msg.get("more_body", False):
                break
        await send({"type": "http.response.body", "body": b"ok"})

    async def _run_stream_after_start():
        nonlocal start_events
        mw = max_mw_cls(_streaming_downstream, max_bytes=100)
        chunks = [b"a" * 60, b"b" * 60]
        i = 0

        async def _recv():
            nonlocal i
            b = chunks[i]
            i += 1
            return {"type": "http.request", "body": b, "more_body": i < len(chunks)}

        async def _send(msg):
            nonlocal start_events
            if msg["type"] == "http.response.start":
                start_events += 1

        await mw({"type": "http", "headers": []}, _recv, _send)

    with pytest.raises(Exception) as stream_exc:
        asyncio.run(_run_stream_after_start())
    assert type(stream_exc.value).__name__ == "_BodyTooLargeError"
    assert start_events == 1

    # 3. Historical forecast alignment matrix: missing, malformed null, mismatched origin_date, and aligned valid
    df_al = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=40, freq="D"),
        "store_id": "S1", "item_id": "I1", "quantity": np.full(40, 5.0),
        "price": 10.0, "promo": 0, "holiday": 0, "category": "CAT",
    })
    pq_al = tmp_path / "al.parquet"
    df_al.to_parquet(pq_al, index=False)
    md_al = tmp_path / "al_models"
    md_al.mkdir()
    np.save(md_al / "val_pred_lgbm_tweedie.npy", np.full((1, 14), 6.0, dtype=np.float32))
    req_sim = CustomSimulateRequest(model_name="lgbm_tweedie", eval_days=14)

    # (a) Missing meta -> fallback
    out_missing = simulate_custom_inventory(pq_al, md_al, req_sim, True)
    assert out_missing["fallback_used"] is True and out_missing["model_used"] == "moving_average_28_causal"

    # (b) Malformed JSON null meta -> fallback (no AttributeError / TypeError)
    (md_al / "val_pred_lgbm_tweedie_meta.json").write_text("null", encoding="utf-8")
    out_null = simulate_custom_inventory(pq_al, md_al, req_sim, True)
    assert out_null["fallback_used"] is True and out_null["model_used"] == "moving_average_28_causal"

    # (c) Mismatched origin_date -> fallback
    good_dates = pd.date_range("2025-01-01", periods=40, freq="D").strftime("%Y-%m-%d").tolist()
    (md_al / "val_pred_lgbm_tweedie_meta.json").write_text(
        json.dumps({
            "origin_date": "2024-12-31",
            "eval_start_date": good_dates[26],
            "eval_end_date": good_dates[39],
            "eval_days": 14,
            "n_skus": 1,
        }),
        encoding="utf-8",
    )
    out_origin_bad = simulate_custom_inventory(pq_al, md_al, req_sim, True)
    assert out_origin_bad["fallback_used"] is True and out_origin_bad["model_used"] == "moving_average_28_causal"

    # (d) Aligned valid meta with NaN predictions -> fallback
    (md_al / "val_pred_lgbm_tweedie_meta.json").write_text(
        json.dumps({
            "origin_date": good_dates[25],
            "eval_start_date": good_dates[26],
            "eval_end_date": good_dates[39],
            "eval_days": 14,
            "n_skus": 1,
        }),
        encoding="utf-8",
    )
    np.save(md_al / "val_pred_lgbm_tweedie.npy", np.array([[np.nan] + [6.0] * 13], dtype=np.float32))
    out_nan = simulate_custom_inventory(pq_al, md_al, req_sim, True)
    assert out_nan["fallback_used"] is True and out_nan["model_used"] == "moving_average_28_causal"

    # (e) Aligned valid finite meta -> accepted
    np.save(md_al / "val_pred_lgbm_tweedie.npy", np.full((1, 14), 6.0, dtype=np.float32))
    out_ok = simulate_custom_inventory(pq_al, md_al, req_sim, True)
    assert out_ok["fallback_used"] is False and out_ok["model_used"] == "lgbm_tweedie_oof_val"

    # 4. Stale worker rejection WITH Experiment & ModelArtifact rows leaves zero leaked DB rows
    #    AND real post-training full_workflow pause/resume publishes atomically + enables standalone discovery.
    s_wf = _make_settings(tmp_path / "wf", enable_dispatcher=False)
    app_wf = create_app(s_wf)
    with TestClient(app_wf) as cl_wf:
        up = cl_wf.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "review018_wf"},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]

        db = app_wf.state.session_factory()
        try:
            jrepo = JobRepository(db)
            jf, _ = jrepo.submit_job(
                owner_id="local",
                job_type="full_workflow",
                dataset_id=ds_id,
                dataset_version=1,
                # Direct support through the last MC review (day 7 EOD plus 13 future days).
                payload={"horizon_days": 21, "validation_days": 14, "num_boost_round": 20, "budget": 400.0},
            )
            claimed1 = jrepo.claim_next_queued_job(lease_sec=60)
            assert claimed1 is not None
            _, tok1 = claimed1
            # Stale publish WITH Experiment + ModelArtifact must roll back cleanly
            now_u = utc_now()
            bad_exp = {
                "id": "exp_stale_leak_check", "owner_id": "local", "dataset_id": ds_id, "dataset_version": 1,
                "kind": "full_workflow", "config_json": {}, "config_hash": "h", "git_commit": "test",
                "status": "completed", "created_at": now_u,
            }
            bad_mdl = [{
                "id": "mdl_stale_leak_check", "owner_id": "local", "experiment_id": "exp_stale_leak_check",
                "dataset_id": ds_id, "dataset_version": 1, "model_name": "lgbm_tweedie",
                "artifact_format": "lightgbm_txt", "artifact_relpath": "x", "artifact_sha256": "y",
                "metrics_json": {}, "feature_cols_json": [], "train_rows": 1, "created_at": now_u,
            }]
            assert jrepo.publish_fenced_result_and_complete(
                job_id=jf.id, worker_token="wrong_tok", result_id="res_stale_exp", owner_id="local",
                dataset_id=ds_id, dataset_version=1, experiment_id="exp_stale_leak_check",
                result_type="full_workflow", summary_json={}, artifact_relpath="x", artifact_sha256="y",
                elapsed_sec=0.5, message="stale", telemetry={},
                experiment_record=bad_exp, model_records=bad_mdl,
            ) is False
            assert db.get(Experiment, "exp_stale_leak_check") is None
            assert db.get(ModelArtifact, "mdl_stale_leak_check") is None
            assert jrepo.get_result_id(jf.id) is None
        finally:
            db.close()

        # Pause Attempt 1 right after training checkpoint is saved (at stage='simulating')
        import optidemand.api.services.worker as worker_mod

        orig_check = worker_mod._check_control

        def _pause_at_simulate(repo_arg, jid_arg):
            j_cur = repo_arg.get_job_any(jid_arg)
            if j_cur is not None and j_cur.stage == "simulating":
                # Verify stale token CANNOT hijack log_relpath WHILE job is actively running!
                assert repo_arg.set_fenced_log_relpath(jid_arg, "stale_token_while_running", "bad/log.jsonl") is False
                return False, True
            return orig_check(repo_arg, jid_arg)

        worker_mod._check_control = _pause_at_simulate
        try:
            rc1 = execute_job(
                job_id=jf.id, worker_token=tok1, database_url=s_wf.database_url,
                storage_dir=s_wf.storage_dir, lease_sec=60, environment="test",
            )
        finally:
            worker_mod._check_control = orig_check
        assert rc1 == 0

        db2 = app_wf.state.session_factory()
        try:
            jrepo2 = JobRepository(db2)
            j_paused = jrepo2.get_job_any(jf.id)
            assert j_paused is not None and j_paused.status == "paused"
            assert j_paused.log_relpath and f"attempt_{tok1[:12]}" in j_paused.log_relpath
            # Nothing committed prematurely before fenced completion
            assert ExperimentRepository(db2).list_models("local", ds_id, version=1) == []
            assert jrepo2.set_fenced_log_relpath(jf.id, "stale_token", "bad/log.jsonl") is False
            jrepo2.resume_job("local", jf.id)
            claimed2 = jrepo2.claim_next_queued_job(lease_sec=60)
            assert claimed2 is not None
            _, tok2 = claimed2
            assert tok2 != tok1
        finally:
            db2.close()

        # Attempt 2 resumes post-training, SKIPS training, and publishes atomically
        train_called_on_resume = False

        def _fail_if_retrained(*_args, **_kwargs):
            nonlocal train_called_on_resume
            train_called_on_resume = True
            raise AssertionError("Training must NOT rerun during post-training resume!")

        orig_train = worker_mod.train_and_evaluate_custom_models
        worker_mod.train_and_evaluate_custom_models = _fail_if_retrained
        try:
            rc2 = execute_job(
                job_id=jf.id, worker_token=tok2, database_url=s_wf.database_url,
                storage_dir=s_wf.storage_dir, lease_sec=60, environment="test",
            )
        finally:
            worker_mod.train_and_evaluate_custom_models = orig_train
        assert rc2 == 0 and train_called_on_resume is False

        db3 = app_wf.state.session_factory()
        try:
            j_done = JobRepository(db3).get_job_any(jf.id)
            assert j_done is not None and j_done.status == "completed"
            assert j_done.log_relpath and f"attempt_{tok2[:12]}" in j_done.log_relpath
            assert j_done.experiment_id is not None
            mdls = ExperimentRepository(db3).list_models("local", ds_id, version=1)
            assert len(mdls) >= 1
            res_rec = ExperimentRepository(db3).get_result_by_job("local", jf.id)
            assert res_rec is not None
            res_dump = json.dumps(res_rec.summary_json)
            assert "pending_experiment_record" not in res_dump
            assert "pending_model_records" not in res_dump
            assert str(tmp_path) not in res_dump
            assert tmp_path.as_posix() not in res_dump
            assert "attempt_models_dir" not in res_dump
            best_m = res_rec.summary_json["train"]["best_model_by_rmse"]
        finally:
            db3.close()

        # Standalone HTTP endpoints discover Attempt 1's published attempt-scoped models via DB!
        fc_r = cl_wf.get(f"/api/v1/datasets/{ds_id}/forecasts", params={"model_name": best_m, "horizon_days": 14})
        assert fc_r.status_code == 200
        assert fc_r.json()["fallback_used"] is False and fc_r.json()["model_used"] == best_m
        sim_r = cl_wf.post(f"/api/v1/datasets/{ds_id}/inventory/simulate", json={"model_name": best_m, "eval_days": 14})
        assert sim_r.status_code == 200
        assert sim_r.json()["fallback_used"] is False and sim_r.json()["model_used"] == f"{best_m}_oof_val"

        # Standalone worker execution for all 3 downstream job types discovers published models!
        for jtype, pl in (
            ("inventory_simulate", {"model_name": best_m, "eval_days": 14}),
            ("monte_carlo", {"model_name": best_m, "n_paths": 30, "seed": 7}),
            ("optimize_budget", {"model_name": best_m, "budget": 400.0}),
        ):
            dbs = app_wf.state.session_factory()
            try:
                jrs = JobRepository(dbs)
                jsub, _ = jrs.submit_job(owner_id="local", job_type=jtype, dataset_id=ds_id, dataset_version=1, payload=pl)
                clm = jrs.claim_next_queued_job(lease_sec=60)
                assert clm is not None and clm[0].id == jsub.id
                tok_s = clm[1]
            finally:
                dbs.close()
            assert execute_job(
                job_id=jsub.id, worker_token=tok_s, database_url=s_wf.database_url,
                storage_dir=s_wf.storage_dir, lease_sec=60, environment="test",
            ) == 0
            dbs2 = app_wf.state.session_factory()
            try:
                rs = ExperimentRepository(dbs2).get_result_by_job("local", jsub.id)
                assert rs is not None and rs.summary_json["fallback_used"] is False
            finally:
                dbs2.close()

        # Incomplete post-training checkpoint (missing pending_model_records) MUST fail explicitly!
        db_inc = app_wf.state.session_factory()
        try:
            jr_i = JobRepository(db_inc)
            j_inc, _ = jr_i.submit_job(
                owner_id="local", job_type="full_workflow", dataset_id=ds_id, dataset_version=1, payload={}
            )
            bad_cp_path = app_wf.state.storage.job_dir("local", j_inc.id) / "checkpoint.json"
            bad_cp_sha = app_wf.state.storage.write_json_atomic(bad_cp_path, {
                "schema_version": "1.0",
                "job_id": j_inc.id,
                "step": "train",
                "completed_steps": ["features", "train"],
                "state": {
                    "experiment_id": "exp_missing_models",
                    "train": {"model_results": [{"model_name": "lgbm_tweedie", "status": "trained"}]},
                    "pending_experiment_record": {"id": "exp_missing_models", "owner_id": "local", "dataset_id": ds_id, "dataset_version": 1},
                    "attempt_models_relpath": "owners/local/missing",
                },
            })
            j_inc_row = db_inc.get(Job, j_inc.id)
            j_inc_row.checkpoint_relpath = app_wf.state.storage.relpath(bad_cp_path)
            j_inc_row.checkpoint_sha256 = bad_cp_sha
            db_inc.commit()
            clm_inc = jr_i.claim_next_queued_job(lease_sec=60)
            assert clm_inc is not None
            _, tok_inc = clm_inc
        finally:
            db_inc.close()
        assert execute_job(
            job_id=j_inc.id, worker_token=tok_inc, database_url=s_wf.database_url,
            storage_dir=s_wf.storage_dir, lease_sec=60, environment="test",
        ) == 1

        # Missing or corrupted SHA-256 on a committed ModelArtifact MUST raise HTTP 409 (never bypass!)
        from optidemand.api.repositories.experiments import resolve_published_models_dir

        db_sha = app_wf.state.session_factory()
        try:
            er_sha = ExperimentRepository(db_sha)
            ma_row = er_sha.list_models("local", ds_id, version=1)[0]
            orig_sha = ma_row.artifact_sha256
            ma_row.artifact_sha256 = ""
            db_sha.commit()
            with pytest.raises(APIError) as exc_empty:
                resolve_published_models_dir(
                    app_wf.state.storage, er_sha, "local", ds_id, 1, ma_row.model_name, tmp_path / "fallback"
                )
            assert exc_empty.value.status_code == 409
            ma_row.artifact_sha256 = "0" * 64
            db_sha.commit()
            with pytest.raises(APIError) as exc_bad:
                resolve_published_models_dir(
                    app_wf.state.storage, er_sha, "local", ds_id, 1, ma_row.model_name, tmp_path / "fallback"
                )
            assert exc_bad.value.status_code == 409
            ma_row.artifact_sha256 = orig_sha
            db_sha.commit()
        finally:
            db_sha.close()
