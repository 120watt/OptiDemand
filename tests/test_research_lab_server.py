"""Research Inventory Lab server tests (requires optional `research` extra: plotly)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.research_lab

from optidemand.inventory.lab_server import app as lab_app  # noqa: E402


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


def test_lab_server_rejects_nan_and_exposes_rc2_c34_banner() -> None:
    client = TestClient(lab_app)
    r_nan = client.post(
        "/api/optimize",
        content=b'{"budget": NaN}',
        headers={"Content-Type": "application/json"},
    )
    assert r_nan.status_code == 422

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "RC2-C34" in r_html.text
    assert "$457,680.69" in r_html.text
    assert "$484,673.72" in r_html.text
