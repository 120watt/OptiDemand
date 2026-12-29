"""Phase 11 release-engineering tests: bundled C34 summaries, container mode boundaries, and configs."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from optidemand.api.app import create_app
from optidemand.api.settings import APISettings

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_bundled_c34_benchmarks_work_without_local_artifacts(tmp_path: Path) -> None:
    empty_artifacts = tmp_path / "empty_benchmarks"
    empty_artifacts.mkdir(parents=True, exist_ok=True)
    settings = APISettings(
        environment="test",
        database_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}",
        storage_dir=tmp_path / "storage",
        local_datasets_dir=tmp_path / "imports",
        m5_benchmarks_dir=empty_artifacts,
        bundled_benchmarks_dir=REPO_ROOT / "benchmarks" / "m5_summary",
        enable_dispatcher=False,
    )
    with TestClient(create_app(settings)) as client:
        # Holdout summary
        r_sum = client.get("/api/v1/benchmarks/m5/summary")
        assert r_sum.status_code == 200
        body_sum = r_sum.json()
        assert body_sum["artifact_source"] == "bundled_aggregate_summary"
        assert body_sum["computed_in_current_session"] is False
        assert body_sum["data"]["leaderboard_all10_holdout"][0]["wrmsse"] == 0.64816

        # RC2-C34 primary attribution
        r_attr = client.get("/api/v1/benchmarks/m5/attribution")
        assert r_attr.status_code == 200
        body_attr = r_attr.json()
        assert body_attr["artifact_source"] == "bundled_aggregate_summary"
        assert body_attr["correction_status"] == "rc2_c34_corrected_primary"
        assert body_attr["data"]["headline_reduction_pct"] == -41.8
        assert body_attr["data"]["shapley_attribution"]["headline_cube"]["shapley_values_dollars"]["policy_rss_eoq_vs_rs"] == -147815.84
        assert body_attr["data"]["historical_superseded"]["phase6d_frozen_reduction_pct"] == -44.52

        # RC2-C34 primary 10-store 30,490-SKU x 112d
        r_fs = client.get("/api/v1/benchmarks/m5/full-scale")
        assert r_fs.status_code == 200
        agg = r_fs.json()["data"]["aggregated_lost_sales_112d"]
        assert agg["snaive7_rs"]["total_relevant_cost"] == 854902.55
        assert agg["snaive7_rss_eoq"]["total_relevant_cost"] == 457680.69
        assert agg["stsb7_rss_eoq"]["total_relevant_cost"] == 477866.82
        assert agg["lgbm_rs_block"]["total_relevant_cost"] == 1048976.6
        assert agg["lgbm_rss_eoq_block"]["total_relevant_cost"] == 484673.72
        assert r_fs.json()["data"]["historical_superseded"]["frozen_sn7_rs_vs_lgbm_rss_eoq_pct"] == -46.62

        # Fold 4 Calibration preserves nulls
        r_cal = client.get("/api/v1/benchmarks/m5/calibration")
        assert r_cal.status_code == 200
        naive = next(m for m in r_cal.json()["data"]["method_comparison"] if m["key"] == "naive_sum_daily_p90")
        assert naive["downstream_fold4_rss_eoq"] is None


def test_container_mode_blocks_arbitrary_local_paths(tmp_path: Path) -> None:
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.csv"
    outside.write_text("date,store_id,item_id,units_sold\n2026-01-01,S1,I1,1\n", encoding="utf-8")

    settings = APISettings(
        environment="test",
        database_url=f"sqlite:///{(tmp_path / 'c.db').as_posix()}",
        storage_dir=tmp_path / "storage",
        local_datasets_dir=imports,
        container_mode=True,
        allow_arbitrary_local_paths=False,
        import_dir_hint="/imports",
        enable_dispatcher=False,
    )
    with TestClient(create_app(settings)) as client:
        loc = client.get("/api/v1/datasets/local").json()
        assert loc["container_mode"] is True
        assert loc["arbitrary_paths_allowed"] is False
        assert loc["import_dir_hint"] == "/imports"

        reg = client.post("/api/v1/datasets/local/register", json={"path": str(outside)})
        assert reg.status_code == 403
        assert reg.json()["error"]["code"] == "path_outside_allowed_dir"


def test_production_posture_fails_closed_without_auth() -> None:
    with pytest.raises(RuntimeError, match="OPTIDEMAND_API_KEYS_JSON"):
        APISettings(
            environment="production",
            allow_unauthenticated_local=False,
            allow_owner_header_in_dev=False,
        ).validate_security_posture()


def test_docker_files_hygiene_and_lf_entrypoint() -> None:
    ep = (REPO_ROOT / "docker" / "backend-entrypoint.sh").read_bytes()
    assert b"\r" not in ep, "backend-entrypoint.sh must use LF line endings for Linux /bin/sh"
    assert b"--workers 1" in ep
    compose = (REPO_ROOT / "compose.yaml").read_text(encoding="utf-8")
    compose_prod = (REPO_ROOT / "compose.prod.yaml").read_text(encoding="utf-8")
    assert "127.0.0.1:${OPTIDEMAND_WEB_PORT:-8080}:8080" in compose
    assert "docker.sock" not in compose
    assert "privileged:" not in compose
    # Phase 11B: project-scoped volumes (no fixed global volume names defeating Compose isolation!)
    assert "name: optidemand_db" not in compose
    assert "name: optidemand_storage" not in compose
    assert "name: optidemand_prod_db" not in compose_prod
    assert "name: optidemand_prod_storage" not in compose_prod
    dockerfile = (REPO_ROOT / "docker" / "backend.Dockerfile").read_text(encoding="utf-8")
    assert "OPTIDEMAND_APP_ROOT=/app" in dockerfile
    assert "OPTIDEMAND_ALEMBIC_INI=/app/alembic.ini" in dockerfile
    assert "OPTIDEMAND_ALEMBIC_DIR=/app/alembic" in dockerfile
    for rel in ("docker/backend.Dockerfile", "docker/frontend.Dockerfile", "docker/nginx.conf", ".dockerignore", "compose.prod.yaml"):
        assert (REPO_ROOT / rel).exists(), f"Missing {rel}"


def test_alembic_resolution_fails_explicitly_when_missing(tmp_path: Path) -> None:
    from optidemand.api.db.session import resolve_alembic_paths

    with pytest.raises(FileNotFoundError, match="OPTIDEMAND_APP_ROOT"):
        resolve_alembic_paths(
            alembic_ini=tmp_path / "missing.ini",
            script_location=tmp_path / "missing_alembic",
        )
    # Valid explicit repo paths pass even when invoked from another directory
    ini, sdir = resolve_alembic_paths(REPO_ROOT / "alembic.ini", REPO_ROOT / "alembic")
    assert ini.is_file() and sdir.is_dir() and any((sdir / "versions").glob("*.py"))


def test_release_workflow_gates_publish_behind_full_verification() -> None:
    import yaml

    wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))
    pub_needs = set(wf["jobs"]["publish"]["needs"])
    assert {"resolve-and-validate", "build-and-verify"}.issubset(pub_needs)
    bv_needs = set(wf["jobs"]["build-and-verify"]["needs"])
    assert {"quality-backend", "quality-frontend", "quality-integration", "quality-security"}.issubset(bv_needs)
    assert "packages: write" not in str(wf.get("permissions", ""))
    assert wf["jobs"]["publish"]["permissions"]["packages"] == "write"


def test_private_proxy_dev_guard_for_docker_bridge_nat(tmp_path: Path) -> None:
    """Loopback-bound dev Compose permits RFC1918 bridge NAT only when explicitly opted in."""
    from fastapi.testclient import TestClient

    from optidemand.api.app import create_app
    from optidemand.api.settings import APISettings

    # 1. Production refuses allow_private_proxy_in_dev=True
    with pytest.raises(RuntimeError, match="OPTIDEMAND_ALLOW_PRIVATE_PROXY_IN_DEV"):
        APISettings(
            environment="production",
            api_key="test-prod-secret",
            allow_unauthenticated_local=False,
            allow_owner_header_in_dev=False,
            allow_private_proxy_in_dev=True,
            database_url=f"sqlite:///{(tmp_path / 'p.db').as_posix()}",
            storage_dir=tmp_path / "pstore",
            enable_dispatcher=False,
        ).validate_security_posture()

    # 2. Default dev (flag False) rejects Docker bridge IP 172.19.0.1 with HTTP 403
    app_default = create_app(
        APISettings(
            environment="development",
            container_mode=True,
            allow_unauthenticated_local=True,
            allow_owner_header_in_dev=False,
            allow_private_proxy_in_dev=False,
            database_url=f"sqlite:///{(tmp_path / 'd1.db').as_posix()}",
            storage_dir=tmp_path / "d1store",
            enable_dispatcher=False,
        )
    )
    with TestClient(app_default, client=("172.19.0.1", 50000)) as cl:
        assert cl.get("/api/v1/datasets").status_code == 403

    # 3. Opt-in dev Compose (container_mode=True, flag True) allows 172.19.0.1, rejects public IP 8.8.8.8
    app_bridge = create_app(
        APISettings(
            environment="development",
            container_mode=True,
            allow_unauthenticated_local=True,
            allow_owner_header_in_dev=False,
            allow_private_proxy_in_dev=True,
            database_url=f"sqlite:///{(tmp_path / 'd2.db').as_posix()}",
            storage_dir=tmp_path / "d2store",
            enable_dispatcher=False,
        )
    )
    with TestClient(app_bridge, client=("172.19.0.1", 50000)) as cl:
        assert cl.get("/api/v1/datasets").status_code == 200
    with TestClient(app_bridge, client=("8.8.8.8", 50000)) as cl:
        assert cl.get("/api/v1/datasets").status_code == 403
