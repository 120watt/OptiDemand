"""Strict real headless Chrome E2E verification & screenshots for Checkpoint 5B.1."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:5173"
API = "http://127.0.0.1:8000"
OUT = Path("artifacts/eval/phase8b1_screenshots")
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
        if btn.count() == 0:
            raise AssertionError(f"Theme toggle button not found (wanted {target}, current {cur})")
        btn.click()
        page.wait_for_timeout(240)
        after = page.evaluate("() => document.documentElement.getAttribute('data-theme') || 'light'")
        if after != target:
            raise AssertionError(f"Theme toggle failed: wanted {target}, got {after}")


def _assert(cond: bool, msg: str, assertions: list[str]) -> None:
    assertions.append(f"{'PASS' if cond else 'FAIL'}: {msg}")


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

        # 1. Polish + Overview Trend shared EChartBox table toggle
        page.goto(f"{URL}/datasets{qs}", wait_until="networkidle")
        page.locator("main").get_by_text("Sample Retail Dataset").first.wait_for(state="visible", timeout=15000)
        ds_txt = page.locator("main").inner_text()
        _assert("1 record" in ds_txt and "1 records" not in ds_txt, "singular '1 record' rendered on Datasets library", assertions)

        page.goto(f"{URL}/datasets?import=1", wait_until="networkidle")
        page.wait_for_selector("text=Max upload size", timeout=15000)
        imp_txt = page.locator("main").inner_text()
        _assert("50 MB" in imp_txt and "52428800" not in imp_txt, "upload limit displayed as '50 MB'", assertions)

        page.goto(f"{URL}/{qs}", wait_until="networkidle")
        page.wait_for_selector("canvas", timeout=15000)
        page.wait_for_timeout(400)
        trend_toggle = page.get_by_role("button", name="View as table").first
        if trend_toggle.count() > 0:
            trend_toggle.click()
            page.wait_for_timeout(200)
            t_rows = page.locator("main table tbody tr").count()
            _assert(t_rows > 0, f"Overview Trend table has {t_rows} rows", assertions)
            page.get_by_role("button", name="View chart").first.click()
            page.wait_for_selector("canvas", timeout=10000)
        else:
            _assert(False, "Overview Trend 'View as table' button missing", assertions)

        # 2. Forecasting: train 14d models, stale state, Part 2 intervals (7/14/28d), Part 3 12x chart/table toggles
        page.goto(f"{URL}/forecasting{qs}", wait_until="networkidle")
        page.wait_for_selector("text=Forecasting workbench", timeout=15000)
        page.get_by_role("button", name="Train & Evaluate").click()
        page.locator("main").get_by_text("Model evaluation leaderboard").wait_for(state="visible", timeout=60000)
        page.locator("main").get_by_text("Latest training run").wait_for(state="visible", timeout=15000)
        page.wait_for_timeout(800)

        # Verify leaderboard rows
        lb_rows = page.locator("main table tbody tr").count()
        _assert(lb_rows >= 4, f"Forecasting leaderboard rendered {lb_rows} trained models", assertions)

        # Verify changing rounds immediately marks latest training run stale & disables exports
        fc_csv = page.get_by_role("button", name="Export CSV").first
        fc_json = page.get_by_role("button", name="Export JSON").first
        _assert(not fc_csv.is_disabled() and not fc_json.is_disabled(), "Forecasting train exports enabled when fresh", assertions)
        page.get_by_label("LightGBM rounds").fill("60")
        page.wait_for_timeout(150)
        _assert(STALE_MSG in page.locator("main").inner_text(), "Forecasting train stale banner appears on edit", assertions)
        _assert(fc_csv.is_disabled() and fc_json.is_disabled(), "Forecasting train exports disabled when stale", assertions)

        # SKU Forecast Chart: Part 2 interval alignment (7d, 14d, 28d) & Part 3 table toggles
        page.get_by_role("tab", name="SKU Forecast Chart").click()
        page.wait_for_selector("canvas", timeout=15000)
        page.wait_for_timeout(1000)

        panel = page.get_by_role("tabpanel")
        primary_sel = panel.get_by_label("Primary model", exact=True)
        horizon_sel = panel.get_by_label("Forecast horizon", exact=True)
        band_cb = panel.get_by_label("Show P10–P90 prediction interval", exact=True)
        _assert(primary_sel.count() == 1 and panel.get_by_label("Compare with", exact=True).count() == 1 and panel.get_by_label("History window", exact=True).count() == 1 and horizon_sel.count() == 1,
                "SKU chart controls have explicit accessible names", assertions)

        # Ensure LightGBM selected
        if "lgbm_tweedie" in [o.get_attribute("value") for o in primary_sel.locator("option").all()]:
            primary_sel.select_option("lgbm_tweedie")
            page.wait_for_timeout(700)

        for h in ("7", "14", "28"):
            horizon_sel.select_option(h)
            page.wait_for_timeout(900)
            enabled = not band_cb.is_disabled()
            hint = page.locator("main").inner_text()
            _assert(enabled, f"LightGBM P10–P90 enabled at {h}d horizon", assertions)
            if h == "28":
                _assert("extrapolated tail day" in hint, "28d LightGBM discloses extrapolated tail excluded from intervals", assertions)

        # Check toggling P10-P90 ON at 28d & inspect all trained models status
        band_cb.check()
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT / "forecasting_sku_28d_band_light_1366.png"), full_page=True)

        # Verify 12 rapid View as table / View chart toggles on 28d LightGBM
        table_ok = True
        row_count = 0
        direct_row_ok = False
        missing_row_ok = False
        headers: list[str] = []
        last_cells: list[str] = []
        for i in range(6):
            page.get_by_role("button", name="View as table").click()
            page.wait_for_timeout(150)
            tbl = page.locator("main .chart-table-wrap table")
            if tbl.count() != 1:
                table_ok = False
                break
            if i == 0:
                headers = tbl.locator("thead th").all_inner_texts()
                rows = tbl.locator("tbody tr")
                row_count = rows.count()
                first_cells = rows.nth(0).locator("td").all_inner_texts()
                last_cells = rows.nth(row_count - 1).locator("td").all_inner_texts()
                # Historical row before val window keeps missing pred/intervals as "—" (never "0")
                missing_row_ok = len(first_cells) >= 5 and first_cells[-1] == "—" and first_cells[-2] == "—"
                # Last returned row from /series is direct day 14 (extrapolated tail truncated by /series), with valid P10 <= P90
                try:
                    p10_v = float(last_cells[-2])
                    p90_v = float(last_cells[-1])
                    direct_row_ok = p10_v <= p90_v
                except (ValueError, IndexError):
                    direct_row_ok = False
                page.screenshot(path=str(OUT / "forecasting_sku_table_light_1366.png"), full_page=True)
            page.get_by_role("button", name="View chart").click()
            page.wait_for_timeout(150)
            if page.locator("main canvas").count() < 1:
                table_ok = False
                break
        _assert(table_ok and row_count == 70, f"12x chart/table toggles intact (rows={row_count}, headers={headers})", assertions)
        _assert(missing_row_ok and direct_row_ok, f"Table keeps missing cells as '—' and direct day 14 P10<=P90 ({last_cells[-2:]})", assertions)

        # Check other trained models have explicit interval status text
        for opt in primary_sel.locator("option").all():
            val = opt.get_attribute("value") or ""
            if val and val != "lgbm_tweedie":
                primary_sel.select_option(val)
                page.wait_for_timeout(450)
                _assert(not band_cb.is_disabled() or "No " in page.locator("main").inner_text() or "fallback" in page.locator("main").inner_text().lower(),
                        f"Model '{val}' reports explicit interval state", assertions)
        primary_sel.select_option("lgbm_tweedie")
        horizon_sel.select_option("14")
        page.wait_for_timeout(600)
        page.screenshot(path=str(OUT / "forecasting_sku_14d_light_1366.png"), full_page=True)

        # 3. Inventory Planner — Defect A (138 -> cap 30 -> stale -> recalc 20) + Advanced params + Policy Simulation stale
        page.goto(f"{URL}/inventory{qs}", wait_until="networkidle")
        page.wait_for_selector("text=Single-SKU replenishment calculator", timeout=15000)
        page.get_by_text("Advanced cost assumptions").click()
        page.wait_for_selector("#inv-default-price", timeout=5000)
        _assert(page.locator("#inv-lost-mult").is_visible(), "Inventory advanced cost controls visible", assertions)

        page.get_by_role("button", name="Calculate Order").click()
        page.locator("main").get_by_text("Recommended Order Quantity").wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(500)
        inv_txt = page.locator("main").inner_text()
        _assert("138 units" in inv_txt, f"Defect A baseline returned 138 units (saw snippet: {'138 units' in inv_txt})", assertions)
        rec_csv = page.get_by_role("button", name="CSV").first
        rec_json = page.get_by_role("button", name="JSON").first
        _assert(not rec_csv.is_disabled() and not rec_json.is_disabled(), "SKU Planner exports enabled when fresh", assertions)

        page.locator("#inv-max-cap").fill("30")
        page.wait_for_timeout(150)
        _assert(STALE_MSG in page.locator("main").inner_text(), "Defect A stale banner appears immediately on cap=30", assertions)
        _assert(rec_csv.is_disabled() and rec_json.is_disabled(), "Defect A CSV & JSON disabled immediately on cap=30", assertions)
        page.screenshot(path=str(OUT / "inventory_stale_light_1366.png"), full_page=True)

        page.get_by_role("button", name="Calculate Order").click()
        page.locator("main").get_by_text("20 units").wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(500)
        _assert(STALE_MSG not in page.locator("main").inner_text(), "Defect A stale cleared after recalc", assertions)
        _assert(not rec_csv.is_disabled() and not rec_json.is_disabled(), "Defect A exports re-enabled after recalc (20 units)", assertions)
        page.screenshot(path=str(OUT / "inventory_recalc20_light_1366.png"), full_page=True)

        # Policy Simulation stale check
        page.get_by_role("tab", name="Policy Simulation").click()
        page.get_by_role("button", name="Run Simulation").click()
        page.locator("main").get_by_text("Policy comparison").wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(700)
        sim_rows = page.locator("main table tbody tr").count()
        _assert(sim_rows >= 1, f"Policy Simulation table has {sim_rows} rows", assertions)
        page.locator("#sim-init-dos").fill("21")
        page.wait_for_timeout(150)
        _assert(STALE_MSG in page.locator("main").inner_text(), "Policy Simulation stale banner on DOS change", assertions)
        _assert(
            page.get_by_role("button", name="CSV").first.is_disabled()
            and page.get_by_role("button", name="JSON").first.is_disabled()
            and page.get_by_role("button", name="Export CSV").first.is_disabled(),
            "Policy Simulation CSV, JSON, and DataTable Export CSV all disabled when stale",
            assertions,
        )

        # Dataset/version switch resets results
        page.goto(f"{URL}/inventory?dataset={ds_id}&version={ds_ver}", wait_until="networkidle")
        page.wait_for_timeout(300)
        _assert(STALE_MSG not in page.locator("main").inner_text(), "Navigating/switching version clears stale result state", assertions)

        # 4. Risk Analysis — Defect B (Demand +25% -> Severe Cost Shock)
        page.goto(f"{URL}/risk{qs}", wait_until="networkidle")
        page.wait_for_selector("text=Monte Carlo risk", timeout=15000)
        page.get_by_text("Advanced cost assumptions").click()
        _assert(page.locator("#risk-default-price").is_visible() and page.locator("#risk-lost-mult").is_visible(),
                "Risk Analysis advanced cost controls visible", assertions)
        page.get_by_role("button", name="Demand +25%").click()
        page.get_by_role("button", name="Run Monte Carlo").click()
        page.locator("main").get_by_text("Risk distribution").wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(700)
        mc_rows = page.locator("main table tbody tr").count()
        _assert(mc_rows >= 1, f"Monte Carlo summary table has {mc_rows} rows", assertions)
        page.get_by_role("button", name="Severe Cost Shock").click()
        page.wait_for_timeout(150)
        _assert(STALE_MSG in page.locator("main").inner_text(), "Defect B stale banner on Severe Cost Shock preset", assertions)
        _assert(
            page.get_by_role("button", name="CSV").first.is_disabled()
            and page.get_by_role("button", name="JSON").first.is_disabled()
            and page.get_by_role("button", name="Export CSV").first.is_disabled(),
            "Defect B MC CSV, JSON, and DataTable Export CSV all disabled when stale",
            assertions,
        )
        page.screenshot(path=str(OUT / "risk_stale_light_1366.png"), full_page=True)

        # 5. Budget Optimizer — Defect C (Moderate -> Restrictive disables ALL exports) + Infeasible transition
        page.goto(f"{URL}/optimizer{qs}", wait_until="networkidle")
        page.wait_for_selector("text=Portfolio budget optimizer", timeout=15000)
        page.get_by_text("Advanced cost assumptions").click()
        _assert(page.locator("#opt-default-price").is_visible() and page.locator("#opt-lost-mult").is_visible(),
                "Optimizer advanced cost controls visible", assertions)
        page.get_by_role("button", name="Moderate ($250)").click()
        page.get_by_role("button", name="Run Optimization").click()
        page.locator("main").get_by_text("Feasible plan verified").wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(700)
        opt_rows = page.locator("main table tbody tr").count()
        _assert(opt_rows >= 1, f"Optimizer recommendations table has {opt_rows} rows", assertions)
        page.get_by_role("button", name="Restrictive ($25)").click()
        page.wait_for_timeout(150)
        _assert(STALE_MSG in page.locator("main").inner_text(), "Defect C stale banner on Restrictive preset", assertions)
        _assert(
            page.get_by_role("button", name="Export Order CSV").is_disabled()
            and page.get_by_role("button", name="JSON").is_disabled()
            and page.get_by_role("button", name="Export CSV").is_disabled(),
            "Defect C ALL actionable & table exports disabled when stale",
            assertions,
        )
        page.screenshot(path=str(OUT / "optimizer_stale_light_1366.png"), full_page=True)

        page.get_by_role("button", name="Infeasible ($25 / 95%)").click()
        page.get_by_role("button", name="Run Optimization").click()
        page.locator("main").get_by_text("No actionable order plan").wait_for(state="visible", timeout=30000)
        page.wait_for_timeout(500)
        inf_txt = page.locator("main").inner_text()
        _assert("Download Diagnostic CSV" in inf_txt and "Export Order CSV" not in inf_txt,
                "Infeasible optimizer blocks actionable CSV and surfaces diagnostic CSV", assertions)
        page.screenshot(path=str(OUT / "optimizer_infeasible_light_1366.png"), full_page=True)

        # 6. Benchmarks evaluation window formatting (Part 4)
        page.goto(f"{URL}/benchmarks", wait_until="networkidle")
        page.wait_for_selector("text=0.64816", timeout=15000)
        page.get_by_role("tab", name="Full-Scale 30k × 112d").click()
        page.wait_for_selector("text=3,414,880", timeout=15000)
        page.wait_for_timeout(500)
        bm_txt = page.locator("main").inner_text()
        _assert("d_1802 – d_1913 (112 days)" in bm_txt, "Benchmark eval window formatted as 'd_1802 – d_1913 (112 days)'", assertions)
        page.screenshot(path=str(OUT / "benchmarks_fullscale_light_1366.png"), full_page=True)

        # 7. Viewport × Theme matrix: 1920, 1366, 768, 390 × Light & Dark
        for vp in ((1920, 1080), (1366, 768), (768, 1024), (390, 844)):
            page.set_viewport_size({"width": vp[0], "height": vp[1]})
            for theme in ("light", "dark"):
                _set_theme(page, theme)
                for slug, rpath in (
                    ("forecasting", f"/forecasting{qs}"),
                    ("inventory", f"/inventory{qs}"),
                    ("risk", f"/risk{qs}"),
                    ("optimizer", f"/optimizer{qs}"),
                    ("benchmarks", "/benchmarks"),
                ):
                    page.goto(f"{URL}{rpath}", wait_until="networkidle")
                    page.wait_for_timeout(450)
                    _check_overflow(page, slug, vp, theme, overflow_issues)
                    if vp in ((1920, 1080), (390, 844)) and theme == "dark" and slug in ("forecasting", "benchmarks"):
                        page.screenshot(path=str(OUT / f"{slug}_{theme}_{vp[0]}.png"), full_page=True)
                    if vp == (390, 844) and theme == "light" and slug in ("forecasting", "inventory", "benchmarks"):
                        page.screenshot(path=str(OUT / f"{slug}_{theme}_{vp[0]}.png"), full_page=True)
        _set_theme(page, "light")
        browser.close()

    failed = [a for a in assertions if a.startswith("FAIL:")]
    report = {
        "assertions": assertions,
        "failed_count": len(failed),
        "overflow_issues": overflow_issues,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "bad_responses": bad_responses,
    }
    Path("artifacts/eval/phase8b1_e2e.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 1 if (failed or overflow_issues or console_errors or page_errors or bad_responses) else 0


if __name__ == "__main__":
    sys.exit(main())
