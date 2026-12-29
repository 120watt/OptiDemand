"""OptiDemand RC2: Joint E2E Workflows 1-9, 6-viewport x Light/Dark visual QA & SPA heap audit.

Non-destructive:
  - Preserves existing user dataset (`Sample Retail Dataset`, v1) read-only (retrained once prior to run).
  - Creates isolated temporary test datasets (`RC2_E2E_A`, `RC2_E2E_B`) and deletes them in `finally`.
  - Fails with nonzero exit code on ANY page error, console error, unexpected HTTP >=400, overflow, or failed check.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:5173"
API = "http://127.0.0.1:8000"
OUT = Path("artifacts/eval/rc2_screenshots")
STALE_MSG = "Inputs changed. Recalculate to update these results."
VIEWPORTS = [(1920, 1080), (1366, 900), (1024, 768), (768, 1024), (390, 844), (360, 800)]


def _req(
    method: str, path: str, body: dict[str, Any] | None = None, expect_json: bool = True
) -> tuple[int, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(API + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode("utf-8")
            if not expect_json:
                return r.status, raw
            return r.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, raw


def _upload_sample(name: str, csv_path: Path, dataset_id: str | None = None) -> dict[str, Any]:
    import mimetypes
    import uuid

    boundary = f"----rc2{uuid.uuid4().hex}"
    parts: list[bytes] = []

    def _field(k: str, v: str) -> None:
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
        )

    _field("name", name)
    if dataset_id:
        _field("dataset_id", dataset_id)
    mime = mimetypes.guess_type(csv_path.name)[0] or "text/csv"
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{csv_path.name}\"\r\nContent-Type: {mime}\r\n\r\n".encode()
        + csv_path.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    payload = b"".join(parts)
    req = urllib.request.Request(
        API + "/api/v1/datasets/upload",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def _set_theme(page, target: str) -> None:
    cur = page.evaluate("() => document.documentElement.getAttribute('data-theme') || 'light'")
    if cur != target:
        btn = page.locator(
            "button[aria-label*='theme' i], button[aria-label*='Dark' i], button[aria-label*='Light' i], button[title*='theme' i]"
        ).first
        btn.click()
        page.wait_for_timeout(200)


def _check_overflow(page, label: str, vp: tuple[int, int], theme: str, issues: list[str]) -> None:
    m = page.evaluate(
        "() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth })"
    )
    if m["sw"] > m["cw"] + 1:
        issues.append(f"{label} [{theme}] @ {vp[0]}x{vp[1]}: scrollWidth={m['sw']} > clientWidth={m['cw']}")


def _record(cond: bool, msg: str, checks: list[str]) -> None:
    checks.append(f"{'PASS' if cond else 'FAIL'}: {msg}")
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    checks: list[str] = []
    overflow_issues: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []
    created_ds: list[str] = []
    allow_409_or_422 = False

    st_list, ds_resp = _req("GET", "/api/v1/datasets")
    assert st_list == 200 and ds_resp["items"], f"Expected existing dataset on port 8000, got {st_list}"
    # Pick existing Sample Retail Dataset (not a temp one)
    sample_ds = next(
        (d for d in ds_resp["items"] if "Sample" in d.get("name", "")),
        ds_resp["items"][0],
    )
    ds_id = sample_ds["id"]
    ds_ver = sample_ds["current_version"]
    qs = f"?dataset={ds_id}&version={ds_ver}"
    sample_csv = Path("samples/custom_retail_sample.csv")

    try:
        # Prepare temp datasets A (v1, v2) and B (v1) for Workflows 1, 6, 7
        ds_a1 = _upload_sample("RC2_E2E_A", sample_csv)
        a_id = ds_a1["id"]
        created_ds.append(a_id)
        ds_a2 = _upload_sample("RC2_E2E_A", sample_csv, dataset_id=a_id)
        ds_b1 = _upload_sample("RC2_E2E_B", sample_csv)
        b_id = ds_b1["id"]
        created_ds.append(b_id)

        _record(
            ds_a2["current_version"] == 2 and a_id != b_id,
            f"Created isolated temp datasets A(v1/v2)={a_id} and B(v1)={b_id}",
            checks,
        )

        # Train A v1 twice to verify Workflow 7 (new immutable model_artifact_id on retrain!)
        st_t1, _ = _req("POST", f"/api/v1/datasets/{a_id}/train", {"version": 1, "horizon_days": 14, "validation_days": 14, "models": ["lgbm_tweedie", "seasonal_naive_7"]})
        _, mdls1 = _req("GET", f"/api/v1/datasets/{a_id}/models?version=1")
        lgb_1 = next((m["id"] for m in (mdls1 or []) if m["model_name"] == "lgbm_tweedie"), None)
        st_t2, _ = _req("POST", f"/api/v1/datasets/{a_id}/train", {"version": 1, "horizon_days": 14, "validation_days": 14, "models": ["lgbm_tweedie", "seasonal_naive_7"]})
        _, mdls2 = _req("GET", f"/api/v1/datasets/{a_id}/models?version=1")
        lgb_2 = next((m["id"] for m in (mdls2 or []) if m["model_name"] == "lgbm_tweedie"), None)
        _record(
            st_t1 == 200 and st_t2 == 200 and bool(lgb_1) and bool(lgb_2) and lgb_1 != lgb_2,
            f"W7: Retraining same model creates distinct immutable artifact IDs ({lgb_1} -> {lgb_2})",
            checks,
        )

        # Verify W5 backend fail-closed 409 on infeasible actionable CSV export
        st_infeas, opt_infeas = _req(
            "POST",
            f"/api/v1/datasets/{ds_id}/inventory/optimize",
            {"version": ds_ver, "budget": 25, "min_fill_rate_pct": 95, "max_skus": 25, "initial_days_of_supply": 0, "params": {"min_order_qty": 2, "case_pack_size": 2}},
        )
        _record(
            st_infeas == 200 and opt_infeas["solution_available"] is False and opt_infeas["actionable_export_allowed"] is False,
            "W5: Infeasible optimization sets solution_available=false & actionable_export_allowed=false",
            checks,
        )
        st_409, _ = _req("GET", f"/api/v1/exports/{opt_infeas['result_id']}?fmt=csv&mode=actionable", expect_json=False)
        st_diag, diag_csv = _req("GET", f"/api/v1/exports/{opt_infeas['result_id']}?fmt=csv&mode=diagnostic", expect_json=False)
        _record(
            st_409 == 409 and st_diag == 200 and "DIAGNOSTIC_NOT_ACTIONABLE" in str(diag_csv),
            f"W5: Actionable CSV export blocked (HTTP {st_409}); diagnostic CSV labelled & allowed (HTTP {st_diag})",
            checks,
        )

        # Check W1 native explainability parity on Sample dataset
        st_ex, ex_data = _req("GET", f"/api/v1/datasets/{ds_id}/explain?version={ds_ver}")
        sku_c = (ex_data or {}).get("sku_contributions") or {}
        _record(
            st_ex == 200 and ex_data.get("available") is True and "saved_forecast_units" in sku_c,
            f"W1: Native Explainability returns saved_forecast_units={sku_c.get('saved_forecast_units')}",
            checks,
        )

        # Browser E2E
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            ctx = browser.new_context(viewport={"width": 1366, "height": 900})
            page = ctx.new_page()
            cdp = ctx.new_cdp_session(page)
            cdp.send("Performance.enable")
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on(
                "console",
                lambda m: console_errors.append(m.text)
                if m.type == "error" and not (allow_409_or_422 and "422" in m.text)
                else None,
            )
            page.on(
                "response",
                lambda r: bad_responses.append(f"{r.status} {r.url}")
                if r.status >= 400
                and "api/v1" in r.url
                and not (allow_409_or_422 and r.status in (409, 422))
                else None,
            )

            # W1: Overview & Forecasting chart-first + Extended tail + Explainability
            page.goto(f"{URL}/{qs}", wait_until="networkidle")
            page.wait_for_selector("canvas", timeout=15000)
            page.wait_for_timeout(500)
            page.screenshot(path=str(OUT / "overview_light_1366.png"), full_page=True)

            page.goto(f"{URL}/forecasting{qs}", wait_until="networkidle")
            page.wait_for_selector("canvas", timeout=15000)
            page.wait_for_timeout(600)
            fc_txt = page.locator("main").inner_text()
            _record(
                "STORE_SOUTH · ACME_SKU_001" in fc_txt and "Forecast origin:" in fc_txt,
                "W1/W3: Forecasting opens on STORE_SOUTH · ACME_SKU_001 with explicit origin",
                checks,
            )

            # Optional dashed Extended tail toggle (switch horizon to 28d if available)
            h_sel = page.locator("select").filter(has_text="28").first
            if h_sel.count() > 0:
                h_sel.select_option("28")
                page.wait_for_timeout(500)
                ext_cb = page.locator("input[type='checkbox']").filter(has=page.locator(".."))
                page.screenshot(path=str(OUT / "forecasting_28d_light_1366.png"), full_page=True)
                _record(
                    "Extended tail" in page.locator("main").inner_text() or ext_cb.count() > 0,
                    "W1: Forecasting 28d horizon surfaces extended-tail control",
                    checks,
                )

            # Repeated chart/table toggle x12 (no disappearing canvas/table regression!)
            toggle_ok = True
            for _i in range(6):
                page.get_by_role("button", name="View as table").click()
                page.wait_for_timeout(120)
                if page.locator("main table tbody tr").count() < 5:
                    toggle_ok = False
                page.get_by_role("button", name="View chart").click()
                page.wait_for_timeout(120)
                if page.locator("main canvas").count() < 1:
                    toggle_ok = False
            _record(toggle_ok, "Chart <-> Table toggle x12 preserves both DOM table & ECharts canvas", checks)

            # W2 + W3: URL deep-link survival & Inventory 138 -> cap 30 stale -> 20 + CalculationSteps
            page.goto(
                f"{URL}/inventory?dataset={ds_id}&version={ds_ver}&store=STORE_NORTH&item=ACME_SKU_001&model=lgbm_tweedie",
                wait_until="networkidle",
            )
            page.wait_for_selector("text=Single-SKU replenishment calculator", timeout=15000)
            page.wait_for_timeout(400)
            page.reload(wait_until="networkidle")
            page.wait_for_selector("text=Single-SKU replenishment calculator", timeout=15000)
            _record(
                "STORE_NORTH" in page.url and "ACME_SKU_001" in page.url and "lgbm_tweedie" in page.url,
                "W3: Deep-link ?store=&item=&model= survives initial mount & page reload",
                checks,
            )

            page.get_by_role("button", name="Calculate Order").click()
            page.locator("main").get_by_text("138 units", exact=True).wait_for(state="visible", timeout=20000)
            inv_txt = page.locator("main").inner_text()
            _record(
                "Why this order?" in inv_txt and "Target Adj." in inv_txt and "Target basis:" in inv_txt,
                "W2: Inventory shows 138 units + CalculationSteps target basis & signed adjustment",
                checks,
            )

            page.locator("#inv-max-cap").fill("30")
            page.wait_for_timeout(150)
            csv_disabled = page.locator("main").get_by_role("button", name="CSV").is_disabled()
            _record(
                STALE_MSG in page.locator("main").inner_text() and csv_disabled,
                "W2: Editing storage cap to 30 immediately marks stale & disables CSV export",
                checks,
            )
            page.get_by_role("button", name="Calculate Order").click()
            page.locator("main").get_by_text("20 units", exact=True).wait_for(state="visible", timeout=20000)
            page.screenshot(path=str(OUT / "inventory_light_1366.png"), full_page=True)

            # W3: Inventory default leader resolves STORE_SOUTH (1,455 > 1,256)
            page.goto(f"{URL}/inventory{qs}", wait_until="networkidle")
            page.wait_for_selector("text=Single-SKU replenishment calculator", timeout=15000)
            page.get_by_role("button", name="Calculate Order").click()
            page.locator("main").get_by_text("Why this order?").wait_for(state="visible", timeout=20000)
            _record(
                "STORE_SOUTH · ACME_SKU_001" in page.locator("main").inner_text(),
                "W3: Default Inventory SKU resolves leading volume STORE_SOUTH · ACME_SKU_001",
                checks,
            )

            # W4: Risk Analysis server-side paired CRN /monte-carlo/compare + invalidation
            page.goto(f"{URL}/risk{qs}", wait_until="networkidle")
            page.wait_for_selector("text=Compare Baseline vs Stress (CRN)", timeout=15000)
            page.get_by_role("button", name="Demand +25%").click()
            page.get_by_role("button", name="Compare Baseline vs Stress (CRN)").click()
            page.locator("main").get_by_text("Paired Baseline vs Stress").wait_for(state="visible", timeout=30000)
            page.wait_for_timeout(300)
            risk_txt = page.locator("main").inner_text()
            _record(
                "CRN path_indexed_v1" in risk_txt and "Paired 95% MC CI" in risk_txt,
                "W4: Risk Analysis renders server-side paired CRN path_indexed_v1 comparison",
                checks,
            )
            page.screenshot(path=str(OUT / "risk_paired_light_1366.png"), full_page=True)
            # Invalidate
            page.get_by_role("button", name="Severe Cost Shock").click()
            page.wait_for_timeout(150)
            all_csv_dis = all(
                b.is_disabled() for b in page.locator("main").get_by_role("button", name="CSV").all()
            )
            _record(
                "Outdated" in page.locator("main").inner_text() and all_csv_dis,
                "W4: Changing stress preset marks paired comparison Outdated & disables CSV",
                checks,
            )

            # W5: Budget Optimizer feasible ($250 4-state), $0 zero-order, and infeasible UI
            page.goto(f"{URL}/optimizer{qs}", wait_until="networkidle")
            page.get_by_role("button", name="Moderate ($250)").click()
            page.get_by_role("button", name="Run Optimization").click()
            page.locator("main").get_by_text("Allocated Spend").wait_for(state="visible", timeout=25000)
            page.wait_for_timeout(300)
            opt_ok_txt = page.locator("main").inner_text()
            _record(
                "Deferred Qty" in opt_ok_txt and "funded" in opt_ok_txt and "Status" in opt_ok_txt,
                "W5: BudgetOptimizer displays 4-state summary, Status badges & Deferred Qty",
                checks,
            )
            page.screenshot(path=str(OUT / "optimizer_light_1366.png"), full_page=True)

            page.get_by_role("button", name="Zero Procurement").click()
            page.get_by_role("button", name="Run Optimization").click()
            page.locator("main").get_by_text("$0 procurement is a legitimate feasible decision").wait_for(state="visible", timeout=25000)
            _record(True, "W5: Zero Procurement ($0) shown as legitimate feasible plan", checks)

            page.get_by_role("button", name="Infeasible ($25 / 95%)").click()
            page.get_by_role("button", name="Run Optimization").click()
            page.locator("main").get_by_text("No actionable order plan").wait_for(state="visible", timeout=25000)
            _record(
                page.get_by_role("button", name="Export Order CSV").count() == 0
                and page.get_by_role("button", name="Download Diagnostic CSV").count() == 1,
                "W5: Infeasible UI hides actionable CSV & exposes Download Diagnostic CSV",
                checks,
            )

            # W6: Dataset switch clears stale deep-link SKU & model
            page.goto(
                f"{URL}/inventory?dataset={a_id}&version=1&store=STORE_NORTH&item=ACME_SKU_001&model=lgbm_tweedie",
                wait_until="networkidle",
            )
            page.wait_for_timeout(400)
            ds_select = page.locator("header select").first
            ds_select.select_option(b_id)
            page.wait_for_timeout(500)
            _record(
                b_id in page.url and "store=" not in page.url and "model=" not in page.url,
                "W6: Switching dataset A -> B clears stale URL store/item/model params",
                checks,
            )

            # W8: Recovery / strict_model 422 displays ErrorState cleanly without crash
            allow_409_or_422 = True
            page.goto(f"{URL}/inventory?dataset={b_id}&version=1", wait_until="networkidle")
            page.locator("#inv-strict-model").check()
            page.locator("#inv-model").select_option("lgbm_tweedie")
            page.get_by_role("button", name="Calculate Order").click()
            page.wait_for_timeout(800)
            err_txt = page.locator("main").inner_text()
            _record(
                "Error" in err_txt or "Retry" in err_txt or "unavailable" in err_txt.lower() or "not found" in err_txt.lower(),
                "W8: Failed strict_model request shows actionable error recovery UI",
                checks,
            )
            allow_409_or_422 = False

            # W9: SavedScenarios CRUD + reload persistence
            page.goto(f"{URL}/inventory{qs}", wait_until="networkidle")
            page.locator("summary", has_text="Saved scenarios").click()
            page.get_by_label("Scenario name").fill("RC2 Smoke Plan")
            page.get_by_role("button", name="Save scenario").click()
            page.wait_for_timeout(250)
            page.reload(wait_until="networkidle")
            page.locator("summary", has_text="Saved scenarios").click()
            persisted = "RC2 Smoke Plan" in page.locator("main").inner_text()
            if persisted:
                del_btn = page.locator("button[aria-label*='Delete RC2 Smoke Plan' i], button[title*='Delete' i]").first
                if del_btn.count() > 0:
                    del_btn.click()
            _record(persisted, "W9: SavedScenarios v2 persists across full page reload", checks)

            # Benchmarks tab with RC2-C34 corrected recomputation notice
            page.goto(f"{URL}/benchmarks{qs}", wait_until="networkidle")
            page.get_by_role("tab", name="Full-Scale 30k × 112d").click()
            page.locator("main").get_by_text("rc2_c34_full30k_112d.json").wait_for(state="visible", timeout=15000)
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT / "benchmarks_fullscale_light_1366.png"), full_page=True)
            _record(
                "$457,680.69" in page.locator("main").inner_text() and "$484,673.72" in page.locator("main").inner_text(),
                "Benchmarks Full-Scale displays verified RC2-C34 corrected comparison",
                checks,
            )

            # SPA Navigation JS Heap Audit (3 full cycles via nav links, zero full reload)
            heaps: list[float] = []
            nav_routes = ["Overview", "Forecasting", "Inventory Planner", "Risk Analysis", "Budget Optimizer", "Benchmarks"]
            page.goto(f"{URL}/{qs}", wait_until="networkidle")
            for _cycle in range(3):
                for name in nav_routes:
                    page.locator("nav a", has_text=name).first.click()
                    page.wait_for_timeout(220)
                metrics = cdp.send("Performance.getMetrics")["metrics"]
                heap_mb = next(m["value"] for m in metrics if m["name"] == "JSHeapUsedSize") / (1024 * 1024)
                heaps.append(round(heap_mb, 2))
            heap_growth = round(heaps[-1] - heaps[0], 2)
            print(f"  [INFO] SPA JS Heap MB across 3 cycles: {heaps} (growth={heap_growth:+.2f} MB)")
            _record(heap_growth < 25.0, f"SPA Heap bounded across 3 cycles: {heaps} (Δ={heap_growth:+.2f} MB)", checks)

            # 6-viewport x Light/Dark overflow sweep + mobile screenshots
            routes = [
                ("overview", f"/{qs}"),
                ("forecasting", f"/forecasting{qs}"),
                ("inventory", f"/inventory{qs}"),
                ("risk", f"/risk{qs}"),
                ("optimizer", f"/optimizer{qs}"),
                ("benchmarks", f"/benchmarks{qs}"),
            ]
            for theme in ("light", "dark"):
                for vp in VIEWPORTS:
                    page.set_viewport_size({"width": vp[0], "height": vp[1]})
                    for label, route in routes:
                        page.goto(f"{URL}{route}", wait_until="networkidle")
                        _set_theme(page, theme)
                        page.wait_for_timeout(250)
                        _check_overflow(page, label, vp, theme, overflow_issues)
                        if vp == (360, 800) and theme == "light" and label == "inventory":
                            page.screenshot(path=str(OUT / "inventory_light_360.png"), full_page=True)
                        if vp == (1366, 900) and theme == "dark" and label in ("overview", "benchmarks", "risk"):
                            page.screenshot(path=str(OUT / f"{label}_dark_1366.png"), full_page=True)

            browser.close()
    finally:
        for tid in created_ds:
            _req("DELETE", f"/api/v1/datasets/{tid}")

    failed_checks = [c for c in checks if c.startswith("FAIL:")]
    print("\n=== RC2 E2E SUMMARY ===")
    print(f"Checks: {len(checks) - len(failed_checks)}/{len(checks)} PASS")
    print(f"Overflow issues (6 vp x 2 themes x 6 routes): {len(overflow_issues)}")
    for oi in overflow_issues:
        print("  OVERFLOW:", oi)
    print(f"Console errors: {len(console_errors)} | Page errors: {len(page_errors)} | Bad API responses: {len(bad_responses)}")
    for e in console_errors + page_errors + bad_responses:
        print("  ERR:", e)

    return 0 if (not failed_checks and not overflow_issues and not console_errors and not page_errors and not bad_responses) else 1


if __name__ == "__main__":
    sys.exit(main())
