"""Part 1.3: Isolated multi-dataset & multi-version switching Chrome E2E verification.

Spins up an isolated temporary FastAPI backend on port 8009 (temp SQLite DB + temp storage)
with Dataset A v1, Dataset A v2, and Dataset B v1. Never touches port 8000 user data!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright

API_PORT = 8009
UI_URL = "http://127.0.0.1:5174"
API_URL = f"http://127.0.0.1:{API_PORT}"


def _wait_ready(url: str, timeout: float = 20.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Service did not become ready: {url}")


def _upload_csv(csv_path: Path, name: str, dataset_id: str | None = None) -> dict:
    import mimetypes
    boundary = "----OptiDemandTestBoundary"
    fields = [("name", name)]
    if dataset_id:
        fields.append(("dataset_id", dataset_id))
    parts: list[bytes] = []
    for k, v in fields:
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
        )
    ctype = mimetypes.guess_type(csv_path.name)[0] or "text/csv"
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{csv_path.name}\"\r\n"
        f"Content-Type: {ctype}\r\n\r\n".encode()
        + csv_path.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        f"{API_URL}/api/v1/datasets/upload",
        data=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def _post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{API_URL}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def _make_dataset_csv(path: Path, store: str, sku: str, start: str, days: int, base: int) -> Path:
    rows = []
    for i, dt in enumerate(pd.date_range(start, periods=days, freq="D")):
        rows.append({
            "date": dt.date().isoformat(),
            "store_id": store,
            "item_id": sku,
            "units_sold": base + (i % 5),
            "unit_price": 12.0,
            "category": "ALPHA" if base < 20 else "OMEGA",
        })
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def main() -> int:
    assertions: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []

    with tempfile.TemporaryDirectory(prefix="od_switch_", ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        env = os.environ.copy()
        env["OPTIDEMAND_DATABASE_URL"] = f"sqlite:///{(tmp / 'iso.db').as_posix()}"
        env["OPTIDEMAND_STORAGE_DIR"] = str(tmp / "storage")
        env["OPTIDEMAND_ENABLE_DISPATCHER"] = "false"
        env["OPTIDEMAND_ENVIRONMENT"] = "test"

        api_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "optidemand.api.main:app", "--host", "127.0.0.1", "--port", str(API_PORT)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # Isolated Vite dev/preview server proxying /api -> 8009
        ui_env = os.environ.copy()
        ui_env["VITE_API_TARGET"] = API_URL
        ui_proc = subprocess.Popen(
            ["cmd", "/c", "npm.cmd", "run", "dev", "--", "--host", "127.0.0.1", "--port", "5174", "--strictPort"],
            cwd="frontend",
            env=ui_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            _wait_ready(f"{API_URL}/api/v1/health", 25)
            _wait_ready(UI_URL, 25)

            # Seed A v1, A v2, B v1 with distinct SKUs & values
            a_v1_csv = _make_dataset_csv(tmp / "a_v1.csv", "STORE_A1", "ITEM_A1", "2025-01-01", 50, 5)
            a_v2_csv = _make_dataset_csv(tmp / "a_v2.csv", "STORE_A2", "ITEM_A2", "2025-02-01", 50, 15)
            b_v1_csv = _make_dataset_csv(tmp / "b_v1.csv", "STORE_B1", "ITEM_B1", "2025-03-01", 50, 30)

            ds_a = _upload_csv(a_v1_csv, "Alpha Retail")
            a_id = ds_a["id"]
            _upload_csv(a_v2_csv, "Alpha Retail", dataset_id=a_id)
            ds_b = _upload_csv(b_v1_csv, "Beta Retail")
            b_id = ds_b["id"]

            _post_json(f"/api/v1/datasets/{a_id}/train", {"version": 1, "models": ["seasonal_naive_7"], "horizon_days": 14, "validation_days": 14})
            _post_json(f"/api/v1/datasets/{a_id}/train", {"version": 2, "models": ["moving_average_28"], "horizon_days": 14, "validation_days": 14})
            _post_json(f"/api/v1/datasets/{b_id}/train", {"version": 1, "models": ["seasonal_tsb_7"], "horizon_days": 14, "validation_days": 14})

            with sync_playwright() as p:
                browser = p.chromium.launch(channel="chrome", headless=True)
                page = browser.new_page(viewport={"width": 1366, "height": 900})
                page.on("pageerror", lambda e: page_errors.append(str(e)))
                page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
                page.on(
                    "response",
                    lambda r: bad_responses.append(f"{r.status} {r.url}")
                    if r.status >= 400 and "api/v1" in r.url
                    else None,
                )

                # Start on Inventory Planner with A v1
                page.goto(f"{UI_URL}/inventory?dataset={a_id}&version=1", wait_until="networkidle")
                page.wait_for_selector("text=Single-SKU replenishment calculator", timeout=20000)
                page.get_by_role("button", name="Calculate Order").click()
                page.locator("main").get_by_text("Recommended Order Quantity").wait_for(state="visible", timeout=20000)
                assert "ITEM_A1" in page.locator("main .metrics").inner_text()
                assertions.append("PASS: A v1 calculated ITEM_A1")

                # Switch dropdown Version: 1 -> 2 (A v1 -> A v2)
                ver_sel = page.locator("header select").nth(1)
                ver_sel.select_option("2")
                page.wait_for_timeout(600)
                txt_v2 = page.locator("main").inner_text()
                assert "Recommended Order Quantity" not in txt_v2, "A v1 recommendation leaked into A v2!"
                assert "version=2" in page.url, f"URL did not update to version=2: {page.url}"
                assertions.append("PASS: A v1 -> A v2 cleared previous recommendation & synced URL")

                # Calculate on A v2 -> must resolve ITEM_A2
                page.get_by_role("button", name="Calculate Order").click()
                page.locator("main").get_by_text("Recommended Order Quantity").wait_for(state="visible", timeout=20000)
                assert "ITEM_A2" in page.locator("main .metrics").inner_text()
                assertions.append("PASS: A v2 calculated ITEM_A2")

                # Switch dropdown Dataset: A -> B (A v2 -> B v1)
                ds_sel = page.locator("header select").nth(0)
                ds_sel.select_option(b_id)
                page.wait_for_timeout(700)
                txt_b = page.locator("main").inner_text()
                assert "Recommended Order Quantity" not in txt_b, "A v2 recommendation leaked into B v1!"
                assert f"dataset={b_id}" in page.url, f"URL did not update to B: {page.url}"
                assertions.append("PASS: A v2 -> B v1 cleared previous result & synced URL")

                page.get_by_role("button", name="Calculate Order").click()
                page.locator("main").get_by_text("Recommended Order Quantity").wait_for(state="visible", timeout=20000)
                assert "ITEM_B1" in page.locator("main .metrics").inner_text()
                assertions.append("PASS: B v1 calculated ITEM_B1")

                # Browser Back restores A v2 URL without leaking B v1 recommendation
                page.go_back()
                page.wait_for_timeout(600)
                assert f"dataset={a_id}" in page.url, f"Back navigation failed: {page.url}"
                assert "ITEM_B1" not in page.locator("main").inner_text(), "ITEM_B1 leaked after browser Back!"
                assertions.append("PASS: Browser Back restored A with zero B v1 leakage")

                # Explicit version -> Latest, then import A v3 and reload
                page.locator("header select").nth(1).select_option("")
                page.wait_for_timeout(400)
                a_v3_csv = _make_dataset_csv(tmp / "a_v3.csv", "STORE_A3", "ITEM_A3", "2025-04-01", 50, 22)
                _upload_csv(a_v3_csv, "Alpha Retail", dataset_id=a_id)
                page.reload(wait_until="networkidle")
                page.wait_for_selector("text=Single-SKU replenishment calculator", timeout=20000)
                page.get_by_role("button", name="Calculate Order").click()
                page.locator("main").get_by_text("Recommended Order Quantity").wait_for(state="visible", timeout=20000)
                assert "ITEM_A3" in page.locator("main .metrics").inner_text()
                assertions.append("PASS: Latest resolved newly imported v3 (ITEM_A3)")

                browser.close()
        finally:
            for proc in (api_proc, ui_proc):
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    proc.terminate()
            for proc in (api_proc, ui_proc):
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    report = {
        "assertions": assertions,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "bad_responses": bad_responses,
    }
    print(json.dumps(report, indent=2))
    return 1 if (console_errors or page_errors or bad_responses) else 0


if __name__ == "__main__":
    sys.exit(main())
