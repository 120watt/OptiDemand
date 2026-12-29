"""Tests for local dataset discovery, live path checker, import, and Phase 10B backend fixes."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from optidemand.api.app import create_app
from optidemand.api.settings import APISettings
from optidemand.inventory.lab_server import app as lab_app


def _make_client(tmp_path: Path, *, max_csv_rows: int = 100) -> tuple[TestClient, Path]:
    local_dir = tmp_path / "external_test"
    local_dir.mkdir(parents=True, exist_ok=True)
    settings = APISettings(
        environment="test",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        storage_dir=tmp_path / "storage",
        local_datasets_dir=local_dir,
        max_csv_rows=max_csv_rows,
        enable_dispatcher=False,
    )
    app = create_app(settings)
    return TestClient(app), local_dir


def _write_sample_csv(path: Path, n_rows: int = 20) -> None:
    lines = ["date,store_id,item_id,units_sold,unit_price"]
    for i in range(n_rows):
        day = (i % 10) + 1
        store = "S1" if i < n_rows // 2 else "S2"
        lines.append(f"2026-01-{day:02d},{store},SKU_1,{(i % 5) + 1},9.99")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_local_discovery_status_and_import(tmp_path: Path) -> None:
    client, local_dir = _make_client(tmp_path, max_csv_rows=100)
    with client:
        good = local_dir / "good_sales.csv"
        _write_sample_csv(good, 20)
        empty = local_dir / "empty.csv"
        empty.write_text("", encoding="utf-8")
        big = local_dir / "too_big.csv"
        _write_sample_csv(big, 120)
        (local_dir / "ignore_me.txt").write_text("hi", encoding="utf-8")

        resp = client.get("/api/v1/datasets/local")
        assert resp.status_code == 200
        # LOW-13: nosniff header present
        assert resp.headers.get("x-content-type-options") == "nosniff"
        body = resp.json()
        by_name = {item["filename"]: item for item in body["items"]}
        assert "ignore_me.txt" not in by_name
        assert by_name["good_sales.csv"]["status"] == "ready"
        assert by_name["good_sales.csv"]["importable"] is True
        assert by_name["empty.csv"]["status"] == "invalid_format"
        assert by_name["too_big.csv"]["status"] == "too_large"
        assert "limit" in by_name["too_big.csv"]["error_message"].lower()

        # Import ready file into DB
        imp = client.post(f"/api/v1/datasets/local/{by_name['good_sales.csv']['id']}/import")
        assert imp.status_code == 201, imp.text
        ds = imp.json()
        assert ds["latest_version"]["row_count"] == 20

        # Oversized file fails closed with 413
        imp_big = client.post(f"/api/v1/datasets/local/{by_name['too_big.csv']['id']}/import")
        assert imp_big.status_code == 413
        assert imp_big.json()["error"]["code"] == "local_file_too_large"

        # LOW-14: invalid model_name on /forecasts returns 422
        bad_fc = client.get(f"/api/v1/datasets/{ds['id']}/forecasts?model_name=totally_fake")
        assert bad_fc.status_code == 422
        assert bad_fc.json()["error"]["code"] == "invalid_model_name"


def test_register_detects_moved_missing_file_and_rejects_bad_paths(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path, max_csv_rows=100)
    with client:
        # Reject relative path
        rel = client.post("/api/v1/datasets/local/register", json={"path": "relative/file.csv"})
        assert rel.status_code == 400
        assert rel.json()["error"]["code"] == "relative_path_rejected"

        # Reject missing file
        missing = tmp_path / "does_not_exist.csv"
        r_miss = client.post("/api/v1/datasets/local/register", json={"path": str(missing)})
        assert r_miss.status_code == 404
        assert r_miss.json()["error"]["code"] == "local_file_missing"

        # Reject unsupported extension
        bad_ext = tmp_path / "notes.txt"
        bad_ext.write_text("abc", encoding="utf-8")
        r_ext = client.post("/api/v1/datasets/local/register", json={"path": str(bad_ext)})
        assert r_ext.status_code == 400
        assert r_ext.json()["error"]["code"] == "invalid_local_file"

        # Register valid external file, then move it away and verify live path check catches it!
        ext_file = tmp_path / "external_custom.csv"
        _write_sample_csv(ext_file, 12)
        reg = client.post(
            "/api/v1/datasets/local/register",
            json={"path": str(ext_file), "name": "My External CSV"},
        )
        assert reg.status_code == 201, reg.text
        sid = reg.json()["id"]
        assert reg.json()["status"] == "ready"

        # Move file
        moved = tmp_path / "external_custom_moved.csv"
        ext_file.rename(moved)

        listed = client.get("/api/v1/datasets/local").json()["items"]
        hit = next(i for i in listed if i["id"] == sid)
        assert hit["exists"] is False
        assert hit["status"] == "missing"
        assert hit["importable"] is False
        assert "moved" in hit["error_message"].lower() or "not found" in hit["error_message"].lower()

        # Import fails closed with explicit error
        imp = client.post(f"/api/v1/datasets/local/{sid}/import")
        assert imp.status_code == 404
        assert imp.json()["error"]["code"] == "local_file_missing"

        # Unregister removes entry without touching the moved file
        dele = client.delete(f"/api/v1/datasets/local/{sid}")
        assert dele.status_code == 204
        assert moved.exists()


def test_lab_server_rejects_unknown_fields_medium12() -> None:
    with TestClient(lab_app) as lab_client:
        resp = lab_client.post(
            "/api/sku-plan",
            json={"store_id": "CA_1", "item_id": "FOODS_1_001", "bogus_field": 123},
        )
        assert resp.status_code == 422
        resp2 = lab_client.post(
            "/api/optimize",
            json={"budget": 500, "unexpected_key": True},
        )
        assert resp2.status_code == 422
