"""Checkpoint 5F: Golden Workflows A-E, native Explainability, SkuPicker, 6-viewport x Light/Dark E2E."""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:5173"
API = "http://127.0.0.1:8000"
OUT = Path("artifacts/eval/phase5f_screenshots")
STALE_MSG = "Inputs changed. Recalculate to update these results."


def _api_get(path: str) -> dict:
    with urllib.request.urlopen(API + path, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def _check_overflow(page, label: str, vp: tuple[int, int], theme: str, issues: list[str]) -> None:
    m = page.evaluate("""() => ({
        sw: document.documentElement.scrollWidth,
        cw: document.documentElement.clientWidth,
    })""")
    if m["sw"] > m["cw"] + 1:
        issues.append(f"{label} [{theme}] @ {vp[0]}x{vp[1]}: scrollWidth={m['sw']} > clientWidth={m['cw']}")


def _set_theme(page, target: str) -> None:
    cur = page.evaluate("() => document.documentElement.getAttribute('data-theme') || 'light'")
    if cur != target:
        btn = page.locator(
            "button[aria-label*='theme' i], button[aria-label*='Dark' i], button[aria-label*='Light' i], button[title*='theme' i]"
        ).first
        btn.click()
        page.wait_for_timeout(200)


def _assert(cond: bool, msg: str, assertions: list[str]) -> None:
    assertions.append(f"{'PASS' if cond else 'FAIL'}: {msg}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    assertions: list[str] = []
    overflow_issues: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []
    timings: dict[str, float] = {}

    ds_items = _api_get("/api/v1/datasets").get("items", [])
    assert ds_items, "Expected Sample Retail Dataset on port 8000"
    ds_id = ds_items[0]["id"]
    ds_ver = ds_items[0]["current_version"]
    qs = f"?dataset={ds_id}&version={ds_ver}"

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(viewport={"width": 1366, "height": 900})
        page = ctx.new_page()
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on(
            "response",
            lambda r: bad_responses.append(f"{r.status} {r.url}")
            if r.status >= 400 and "api/v1" in r.url
            else None,
        )

        # Workflow A: Overview (exceptions & cross-links) + first-load timing
        t0 = time.perf_counter()
        page.goto(f"{URL}/{qs}", wait_until="networkidle")
        page.wait_for_selector("canvas", timeout=15000)
        timings["overview_first_chart_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        page.wait_for_timeout(600)
        ov_txt = page.locator("main").inner_text()
        _assert("Items Requiring Attention" in ov_txt and "Plan this SKU" in ov_txt, "Overview shows exceptions & cross-workspace links", assertions)
        page.screenshot(path=str(OUT / "overview_light_1366.png"), full_page=True)

        # Workflow A cont.: Forecasting (chart-first SKU Forecast default + SkuPicker + Explainability + Compare Models)
        page.goto(f"{URL}/forecasting{qs}", wait_until="networkidle")
        page.wait_for_selector("canvas", timeout=15000)
        page.wait_for_timeout(800)
        fc_default_txt = page.locator("main").inner_text()
        _assert("STORE_SOUTH · ACME_SKU_001" in fc_default_txt, "Forecasting opens chart-first on leading SKU STORE_SOUTH · ACME_SKU_001", assertions)
        _assert("Forecast origin:" in fc_default_txt, "Forecasting chart displays explicit forecast origin date", assertions)
        page.screenshot(path=str(OUT / "forecasting_chartfirst_light_1366.png"), full_page=True)

        # Check P10-P90 enabled + toggle band ON + swatch visible
        band_cb = page.get_by_role("tabpanel").get_by_label("Show P10–P90 prediction interval", exact=True)
        _assert(not band_cb.is_disabled(), "LightGBM P10–P90 band enabled on chart-first view", assertions)
        band_cb.check()
        page.wait_for_timeout(300)
        _assert("P10–P90 band" in page.locator("main").inner_text(), "P10–P90 legend swatch rendered when band active", assertions)

        # Compare Models tab (baseline Δ column)
        page.get_by_role("tab", name="Compare Models").click()
        page.wait_for_selector("text=Model evaluation leaderboard", timeout=15000)
        page.wait_for_timeout(600)
        _assert("Δ RMSE vs base" in page.locator("main").inner_text(), "Model Comparison shows baseline Δ RMSE column", assertions)
        page.screenshot(path=str(OUT / "forecasting_compare_light_1366.png"), full_page=True)

        # Explainability tab (native LightGBM gain + TreeSHAP)
        page.get_by_role("tab", name="Explainability").click()
        page.wait_for_selector("text=Native LightGBM Feature Importance", timeout=15000)
        page.wait_for_timeout(600)
        ex_txt = page.locator("main").inner_text()
        _assert("Non-causal associative explanation" in ex_txt and "STORE_SOUTH" in ex_txt and "Step-1 TreeSHAP" in ex_txt,
                "Native LightGBM Explainability renders gain share & STORE_SOUTH TreeSHAP contributions", assertions)
        page.screenshot(path=str(OUT / "forecasting_explain_light_1366.png"), full_page=True)

        # Workflow B: Inventory Planner (default leader SOUTH -> explicit NORTH 138 -> cap 30 -> 20 + Why this order)
        page.goto(f"{URL}/inventory{qs}", wait_until="networkidle")
        page.wait_for_selector("text=Single-SKU replenishment calculator", timeout=15000)
        page.get_by_role("button", name="Calculate Order").click()
        page.locator("main").get_by_text("Why this order?").wait_for(state="visible", timeout=20000)
        page.wait_for_timeout(400)
        inv_s = page.locator("main").inner_text()
        _assert("STORE_SOUTH · ACME_SKU_001" in inv_s and "highest observed volume" in inv_s,
                "Inventory default resolves STORE_SOUTH · ACME_SKU_001 (actual volume leader)", assertions)
        _assert("Why this order?" in inv_s and "1. Expected Demand" in inv_s,
                "Inventory renders backend-derived 'Why this order?' step breakdown", assertions)
        page.screenshot(path=str(OUT / "inventory_south_why_light_1366.png"), full_page=True)

        # Select explicit STORE_NORTH via SkuPicker -> 138 -> cap 30 stale -> 20
        page.locator("#inv-sku-trigger").click()
        page.wait_for_selector("#inv-sku-search", timeout=5000)
        page.locator("#inv-sku-search").fill("ACME_SKU_001")
        page.wait_for_timeout(500)
        page.locator(".sku-picker-row", has_text="STORE_NORTH").first.click()
        page.wait_for_timeout(200)
        page.get_by_role("button", name="Calculate Order").click()
        page.locator("main").get_by_text("138 units", exact=True).wait_for(state="visible", timeout=20000)
        _assert("explicit" in page.locator("main").inner_text(), "Explicit STORE_NORTH 138-unit fixture verified", assertions)

        page.locator("#inv-max-cap").fill("30")
        page.wait_for_timeout(150)
        _assert(STALE_MSG in page.locator("main").inner_text(), "Inventory stale banner on cap=30", assertions)
        page.get_by_role("button", name="Calculate Order").click()
        page.locator("main").get_by_text("20 units", exact=True).wait_for(state="visible", timeout=20000)
        _assert("max storage capacity" in page.locator("main").inner_text().lower(), "Capacity clamp badge rendered on 20-unit result", assertions)
        page.screenshot(path=str(OUT / "inventory_clamped_light_1366.png"), full_page=True)

        # Policy Simulation tab
        page.get_by_role("tab", name="Policy Simulation").click()
        page.get_by_role("button", name="Run Simulation").click()
        page.locator("main").get_by_text("Cost/Fulfilled").wait_for(state="visible", timeout=20000)
        page.wait_for_timeout(400)
        _assert(page.locator("main table tbody tr").count() == 4, "Policy Simulation renders 4 policies with Cost/Fulfilled", assertions)
        page.screenshot(path=str(OUT / "inventory_sim_light_1366.png"), full_page=True)

        # Workflow C: Risk Analysis (Baseline vs Stress same-seed delta + stale)
        page.goto(f"{URL}/risk{qs}", wait_until="networkidle")
        page.wait_for_selector("text=Compare vs Baseline", timeout=15000)
        page.get_by_role("button", name="Compare vs Baseline (same seed)").click()
        page.wait_for_timeout(900)
        page.get_by_role("button", name="Demand +25%").click()
        page.get_by_role("button", name="Run Monte Carlo").click()
        page.locator("main").get_by_text("Baseline vs Stress Delta").wait_for(state="visible", timeout=25000)
        page.wait_for_timeout(400)
        _assert("Synthetic stress scenario" in page.locator("main").inner_text(), "Risk Analysis renders same-seed Baseline vs Stress delta", assertions)
        page.screenshot(path=str(OUT / "risk_compare_light_1366.png"), full_page=True)

        # Workflow D: Budget Optimizer (friendly labels, KPI strip, Reason col, infeasible)
        page.goto(f"{URL}/optimizer{qs}", wait_until="networkidle")
        page.get_by_role("button", name="Moderate ($250)").click()
        page.get_by_role("button", name="Run Optimization").click()
        page.locator("main").get_by_text("Allocated Spend").wait_for(state="visible", timeout=25000)
        page.wait_for_timeout(500)
        opt_txt = page.locator("main").inner_text()
        _assert("MILP Optimizer (HiGHS)" in opt_txt and "Remaining Budget" in opt_txt and "Reason" in opt_txt,
                "Optimizer shows friendly labels, budget KPI strip & allocation reasons", assertions)
        page.screenshot(path=str(OUT / "optimizer_feasible_light_1366.png"), full_page=True)

        # Workflow E: Benchmarks (Full-Scale Cost vs Service & Ops view tabs + non-conflated disclosure)
        page.goto(f"{URL}/benchmarks", wait_until="networkidle")
        page.get_by_role("tab", name="Policy Attribution").click()
        page.wait_for_selector("text=Key methodological disclosure", timeout=15000)
        page.wait_for_timeout(400)
        _assert("do NOT establish LightGBM forecast superiority" in page.locator("main").inner_text(),
                "Benchmarks discloses non-conflated EOQ vs forecast finding", assertions)
        page.get_by_role("tab", name="Full-Scale 30k × 112d").click()
        page.wait_for_selector("text=d_1802 – d_1913 (112 days)", timeout=15000)
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / "benchmarks_cost_light_1366.png"), full_page=True)
        page.get_by_role("button", name="Service & Ops").click()
        page.wait_for_timeout(300)
        _assert("Cycle SL" in page.locator("main table thead").inner_text() and "Orders" in page.locator("main table thead").inner_text(),
                "Full-Scale Service & Ops view cleanly displays Cycle SL & Orders", assertions)
        page.screenshot(path=str(OUT / "benchmarks_ops_light_1366.png"), full_page=True)

        # Memory & 6-viewport x Light/Dark overflow sweep
        heap_start = page.evaluate("() => performance.memory ? performance.memory.usedJSHeapSize / 1048576 : null")
        for vp in ((1920, 1080), (1366, 768), (1024, 768), (768, 1024), (390, 844), (360, 800)):
            page.set_viewport_size({"width": vp[0], "height": vp[1]})
            for theme in ("light", "dark"):
                _set_theme(page, theme)
                for slug, rpath in (
                    ("overview", f"/{qs}"),
                    ("forecasting", f"/forecasting{qs}"),
                    ("inventory", f"/inventory{qs}"),
                    ("risk", f"/risk{qs}"),
                    ("optimizer", f"/optimizer{qs}"),
                    ("benchmarks", "/benchmarks"),
                ):
                    page.goto(f"{URL}{rpath}", wait_until="networkidle")
                    page.wait_for_timeout(320)
                    _check_overflow(page, slug, vp, theme, overflow_issues)
                    if vp == (1920, 1080) and theme == "dark" and slug == "overview":
                        page.screenshot(path=str(OUT / "overview_dark_1920.png"), full_page=True)
                    if vp == (360, 800) and theme == "light" and slug in ("forecasting", "inventory"):
                        page.screenshot(path=str(OUT / f"{slug}_light_360.png"), full_page=True)
        _set_theme(page, "light")
        heap_end = page.evaluate("() => performance.memory ? performance.memory.usedJSHeapSize / 1048576 : null")
        browser.close()

    failed = [a for a in assertions if a.startswith("FAIL:")]
    report = {
        "assertions": assertions,
        "failed_count": len(failed),
        "timings": timings,
        "js_heap_mb": {
            "before_sweep": round(heap_start, 2) if heap_start else None,
            "after_72_route_loads": round(heap_end, 2) if heap_end else None,
        },
        "overflow_issues": overflow_issues,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "bad_responses": bad_responses,
    }
    Path("artifacts/eval/phase5f_e2e.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 1 if (failed or overflow_issues or console_errors or page_errors or bad_responses) else 0


if __name__ == "__main__":
    sys.exit(main())
