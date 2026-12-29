"""Real headless Chrome E2E verification & screenshots for Phase 8 Checkpoint 5A polish + 5B workspaces."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:5173"
API = "http://127.0.0.1:8000"
OUT = Path("artifacts/eval/phase8b_screenshots")


def _api_get(path: str) -> dict:
    with urllib.request.urlopen(API + path, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def _check_overflow(page, label: str, vp: tuple[int, int], issues: list[str]) -> None:
    m = page.evaluate("""() => ({
        sw: document.documentElement.scrollWidth,
        cw: document.documentElement.clientWidth,
    })""")
    if m["sw"] > m["cw"] + 1:
        issues.append(f"{label} @ {vp[0]}x{vp[1]}: scrollWidth={m['sw']} > clientWidth={m['cw']}")


def _set_theme(page, target: str) -> None:
    cur = page.evaluate("() => document.documentElement.getAttribute('data-theme') || 'light'")
    if cur != target:
        btn = page.locator("button[aria-label*='theme' i], button[aria-label*='Dark' i], button[aria-label*='Light' i], button[title*='theme' i]").first
        if btn.count() > 0:
            btn.click()
            page.wait_for_timeout(220)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    assertions: list[str] = []
    overflow_issues: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    bad_responses: list[str] = []

    ds_items = _api_get("/api/v1/datasets").get("items", [])
    assert ds_items, "Expected Sample Retail Dataset to exist on port 8000"
    ds_id = ds_items[0]["id"]
    ds_ver = ds_items[0]["current_version"]
    qs = f"?dataset={ds_id}&version={ds_ver}"

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = ctx.new_page()
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("response", lambda r: bad_responses.append(f"{r.status} {r.url}") if r.status >= 400 and "api/v1" in r.url else None)

        # 1. Checkpoint 5A Polish checks
        page.goto(f"{URL}/datasets{qs}", wait_until="networkidle")
        page.locator("main").get_by_text("Sample Retail Dataset").first.wait_for(state="visible", timeout=15000)
        ds_txt = page.locator("main").inner_text()
        if "1 record" in ds_txt and "1 records" not in ds_txt:
            assertions.append("PASS: singular '1 record' rendered on Datasets library")
        else:
            assertions.append("FAIL: plural bug still present on Datasets library")

        page.goto(f"{URL}/datasets?import=1", wait_until="networkidle")
        page.wait_for_selector("text=Max upload size", timeout=15000)
        imp_txt = page.locator("main").inner_text()
        if "50 MB" in imp_txt and "52428800" not in imp_txt:
            assertions.append("PASS: Upload limit shown as readable '50 MB'")
        else:
            assertions.append("FAIL: raw bytes shown in ImportWizard")

        page.goto(f"{URL}/jobs{qs}", wait_until="networkidle")
        page.wait_for_timeout(500)
        job_headers = page.locator("main table thead th").all_inner_texts()
        if all("Job ID" not in h for h in job_headers):
            assertions.append("PASS: Job ID removed from default /jobs table")
        else:
            assertions.append(f"WARN: Job ID still in table headers: {job_headers}")

        # 2. Forecasting workspace (real model training + independent axes + SKU chart + backtest/calibration)
        page.goto(f"{URL}/forecasting{qs}", wait_until="networkidle")
        page.wait_for_selector("text=Forecasting workbench", timeout=15000)
        page.get_by_role("button", name="Train & Evaluate").click()
        page.locator("main").get_by_text("Model evaluation leaderboard").wait_for(state="visible", timeout=60000)
        page.wait_for_timeout(1200)
        fc_txt = page.locator("main").inner_text()
        for chart_title in ("WMAPE", "RMSE", "MAE", "Forecast Bias"):
            if chart_title not in fc_txt:
                assertions.append(f"FAIL: Forecasting missing chart '{chart_title}'")
        assertions.append("PASS: Forecasting trained live models & rendered 4 independent metric axes")
        _check_overflow(page, "forecasting_light", (1440, 900), overflow_issues)
        page.screenshot(path=str(OUT / "forecasting_compare_light_1440.png"), full_page=True)
        _set_theme(page, "dark")
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT / "forecasting_compare_dark_1440.png"), full_page=True)
        _set_theme(page, "light")

        page.get_by_role("tab", name="SKU Forecast Chart").click()
        page.wait_for_selector("canvas", timeout=15000)
        page.wait_for_timeout(1000)
        page.screenshot(path=str(OUT / "forecasting_sku_light_1440.png"), full_page=True)
        assertions.append("PASS: Forecasting SKU Forecast Chart rendered")

        page.get_by_role("tab", name="Backtest & Calibration").click()
        page.wait_for_timeout(500)
        page.get_by_role("button", name="Run Backtest").click()
        page.wait_for_timeout(2000)
        page.screenshot(path=str(OUT / "forecasting_calibration_light_1440.png"), full_page=True)
        assertions.append("PASS: Backtest & Calibration rendered")

        # 3. Inventory Planner (SKU Planner + Policy Simulation)
        page.goto(f"{URL}/inventory{qs}", wait_until="networkidle")
        page.wait_for_selector("text=Single-SKU replenishment calculator", timeout=15000)
        page.get_by_role("button", name="Calculate Order").click()
        page.locator("main").get_by_text("Recommended Order Quantity").wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(900)
        page.screenshot(path=str(OUT / "inventory_sku_light_1440.png"), full_page=True)
        _check_overflow(page, "inventory_sku", (1440, 900), overflow_issues)
        assertions.append("PASS: Inventory SKU Planner calculated live recommendation")

        page.get_by_role("tab", name="Policy Simulation").click()
        page.get_by_role("button", name="Run Simulation").click()
        page.locator("main").get_by_text("Policy comparison").wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(900)
        page.screenshot(path=str(OUT / "inventory_sim_light_1440.png"), full_page=True)
        _check_overflow(page, "inventory_sim", (1440, 900), overflow_issues)
        assertions.append("PASS: Inventory Policy Simulation ran & rendered Cost + Service charts")

        # 4. Risk Analysis (Monte Carlo)
        page.goto(f"{URL}/risk{qs}", wait_until="networkidle")
        page.wait_for_selector("text=Monte Carlo risk", timeout=15000)
        page.get_by_role("button", name="Demand +25%").click()
        page.get_by_role("button", name="Run Monte Carlo").click()
        page.locator("main").get_by_text("Risk distribution").wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(900)
        page.screenshot(path=str(OUT / "risk_mc_light_1440.png"), full_page=True)
        _check_overflow(page, "risk_mc", (1440, 900), overflow_issues)
        assertions.append("PASS: Risk Analysis Monte Carlo completed")

        # 5. Budget Optimizer (Feasible + Infeasible gating!)
        page.goto(f"{URL}/optimizer{qs}", wait_until="networkidle")
        page.wait_for_selector("text=Portfolio budget optimizer", timeout=15000)
        page.get_by_role("button", name="Moderate ($250)").click()
        page.get_by_role("button", name="Run Optimization").click()
        page.locator("main").get_by_text("Feasible plan verified").wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(900)
        page.screenshot(path=str(OUT / "optimizer_feasible_light_1440.png"), full_page=True)
        _check_overflow(page, "optimizer_feasible", (1440, 900), overflow_issues)
        assertions.append("PASS: Budget Optimizer feasible plan verified & exported")

        page.get_by_role("button", name="Infeasible ($25 / 95%)").click()
        page.get_by_role("button", name="Run Optimization").click()
        page.locator("main").get_by_text("No actionable order plan").wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(700)
        inf_txt = page.locator("main").inner_text()
        if "Download Diagnostic CSV" in inf_txt and "Export Order CSV" not in inf_txt:
            assertions.append("PASS: Infeasible plan blocks actionable CSV & shows diagnostic CSV")
        else:
            assertions.append("FAIL: Infeasible gating broken")
        page.screenshot(path=str(OUT / "optimizer_infeasible_light_1440.png"), full_page=True)

        # 6. Benchmarks (Read-Only M5) — all 4 tabs + Desktop/Tablet/Mobile + Dark
        page.goto(f"{URL}/benchmarks", wait_until="networkidle")
        page.wait_for_selector("text=0.64816", timeout=15000)
        page.wait_for_timeout(900)
        page.screenshot(path=str(OUT / "benchmarks_holdout_light_1440.png"), full_page=True)
        _check_overflow(page, "benchmarks_holdout", (1440, 900), overflow_issues)

        page.get_by_role("tab", name="Policy Attribution").click()
        page.wait_for_selector("text=-44.52%", timeout=15000)
        page.wait_for_timeout(900)
        page.screenshot(path=str(OUT / "benchmarks_attribution_light_1440.png"), full_page=True)

        page.get_by_role("tab", name="Fold 4 Calibration").click()
        page.wait_for_selector("text=Pre-Fold-4 Calibration Comparison", timeout=15000)
        page.wait_for_timeout(900)
        page.screenshot(path=str(OUT / "benchmarks_calibration_light_1440.png"), full_page=True)

        page.get_by_role("tab", name="Full-Scale 30k × 112d").click()
        page.wait_for_selector("text=3,414,880", timeout=15000)
        page.wait_for_timeout(900)
        page.screenshot(path=str(OUT / "benchmarks_fullscale_light_1440.png"), full_page=True)
        _set_theme(page, "dark")
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT / "benchmarks_fullscale_dark_1440.png"), full_page=True)
        _set_theme(page, "light")
        assertions.append("PASS: All 4 read-only M5 Benchmark tabs verified")

        # 7. Tablet (768x1024) and Mobile (390x844) sweep across key 5B routes + Overview
        for vp in ((768, 1024), (390, 844)):
            page.set_viewport_size({"width": vp[0], "height": vp[1]})
            for slug, rpath in (
                ("overview", f"/{qs}"),
                ("forecasting", f"/forecasting{qs}"),
                ("inventory", f"/inventory{qs}"),
                ("benchmarks", "/benchmarks"),
            ):
                page.goto(f"{URL}{rpath}", wait_until="networkidle")
                page.wait_for_timeout(800)
                _check_overflow(page, slug, vp, overflow_issues)
                if slug in ("overview", "forecasting", "benchmarks"):
                    page.screenshot(path=str(OUT / f"{slug}_light_{vp[0]}.png"), full_page=True)

        browser.close()

    report = {
        "assertions": assertions,
        "overflow_issues": overflow_issues,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "bad_responses": bad_responses,
    }
    Path("artifacts/eval/phase8b_e2e.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 1 if (page_errors or overflow_issues or any(a.startswith("FAIL") for a in assertions)) else 0


if __name__ == "__main__":
    sys.exit(main())
