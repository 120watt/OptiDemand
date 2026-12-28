"""Real headless Chrome Playwright E2E test & screenshot suite for Phase 6E (Checkpoint 3C)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8768/"
OUT_DIR = Path("artifacts/eval/phase6e_screenshots")
WIDTHS = (1920, 1600, 1366, 1280, 1024, 768, 390)
TABS = ("secA", "secB", "secC", "secD", "secE", "secF", "secG")
FORBIDDEN_VISIBLE_IDS = (
    "lgbm_direct_3bucket",
    "proven_infeasible_on_grid",
    "solved_exact_on_grid",
    "feasible_deferred_pending_runtime_budget",
    "snaive7_rss_eoq",
    "rss_no_eoq",
    "demand_plus_10",
    "seasonal_spike_40",
    "holding_plus_50",
)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    console_errors: list[str] = []
    width_results: list[dict] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(viewport={"width": 1366, "height": 900})
        page = ctx.new_page()
        page.on("pageerror", lambda e: console_errors.append(f"PAGEERROR: {e}"))
        page.on("console", lambda m: console_errors.append(f"CONSOLE_ERR: {m.text}") if m.type == "error" else None)

        page.goto(URL, wait_until="networkidle")
        page.wait_for_function("() => document.querySelector('#ovTable tbody tr') !== null", timeout=15000)
        page.wait_for_function("() => document.querySelector('#bHeroQty')?.textContent?.includes('units')", timeout=15000)
        page.wait_for_function("() => document.querySelector('#fMethodTable tbody tr') !== null", timeout=15000)
        page.wait_for_timeout(800)

        # 1. Verify opaque sticky header
        th_style = page.evaluate("""() => {
            const th = document.querySelector('#ovTable thead th');
            if (!th) return null;
            const cs = getComputedStyle(th);
            return {bg: cs.backgroundColor, pos: cs.position, z: cs.zIndex};
        }""")
        print("Sticky TH:", th_style)
        if not th_style or "rgba" in th_style["bg"] or th_style["pos"] != "sticky" or int(th_style["z"] or 0) < 3:
            failures.append(f"Sticky header failed: {th_style}")

        # 2. Check EVERY tab for ZERO visible raw JSON <pre> blocks & ZERO raw Python identifiers!
        for t_id in TABS:
            page.click(f"button[data-tab='{t_id}']")
            page.wait_for_timeout(450)
            audit = page.evaluate("""() => {
                const sec = document.querySelector('section.tab.active');
                const openPres = Array.from(sec.querySelectorAll('pre')).filter(el => {
                    if (el.closest('details:not([open])')) return false;
                    const r = el.getBoundingClientRect();
                    return r.height > 0 && r.width > 0 && getComputedStyle(el).visibility !== 'hidden';
                }).length;
                // Extract visible text excluding closed <details>
                const clone = sec.cloneNode(true);
                clone.querySelectorAll('details').forEach(d => d.remove());
                const vis = clone.innerText || '';
                const looksLikeJson = /\\{\\s*"[a-z_]+":/.test(vis);
                return {openPres, looksLikeJson, visSnippet: vis.slice(0, 300), vis};
            }""")
            if audit["openPres"] > 0:
                failures.append(f"Visible <pre> JSON block by default in {t_id}: count={audit['openPres']}")
            if audit["looksLikeJson"]:
                failures.append(f"Raw JSON-like text visible by default in {t_id}")
            for bad in FORBIDDEN_VISIBLE_IDS:
                if bad in audit["vis"]:
                    failures.append(f"Raw identifier '{bad}' visible in {t_id}")
            page.screenshot(path=str(OUT_DIR / f"{t_id}_1366.png"), full_page=True)

        # 3. Interactive checks: Tab B Product Planner
        page.click("button[data-tab='secB']")
        page.fill("#bMoq", "10")
        page.fill("#bPack", "6")
        page.click("#bRun")
        page.wait_for_timeout(800)
        b_adj = page.locator("#bAdjFlow").text_content() or ""
        if "MOQ = 10" not in b_adj or "Pack = 6" not in b_adj:
            failures.append(f"Tab B adjustments flow failed: {b_adj[:120]}")
        # Open collapsible Step-by-Step Math drawer and verify content
        page.click("#bMathDetails > summary")
        page.wait_for_timeout(200)
        if "Wholesale Cost Proxy" not in (page.locator("#bStepMath").text_content() or ""):
            failures.append("Tab B expandable step-by-step math missing.")
        page.click("#bMathDetails > summary")  # close back

        # 4. Interactive checks: Tab D Path selector, Cube selector, Matrix filters
        page.click("button[data-tab='secD']")
        page.wait_for_timeout(300)
        for path_v in ("forward", "reverse", "shapley"):
            page.click(f"#dPathBar button[data-path='{path_v}']")
            page.wait_for_timeout(150)
        for cube_v in ("eoq_cube_within_rss", "order_fee_interaction_cube", "headline_cube"):
            page.click(f"#dCubeBar button[data-cube='{cube_v}']")
            page.wait_for_timeout(150)
        cnt_all = page.locator("#dMatrixCount").text_content() or ""
        page.select_option("#dFiltEoq", "on")
        page.wait_for_timeout(150)
        cnt_eoq = page.locator("#dMatrixCount").text_content() or ""
        if cnt_all == cnt_eoq or "Showing 0 " in cnt_eoq:
            failures.append(f"Tab D EOQ filter failed: all='{cnt_all}' eoq='{cnt_eoq}'")
        page.select_option("#dFiltEoq", "ALL")

        # 5. Interactive checks: Tab E Segmentation switcher + Live MC
        page.click("button[data-tab='secE']")
        page.wait_for_timeout(300)
        for seg_v in ("by_store", "by_category", "by_regime"):
            page.click(f"#eSegBar button[data-seg='{seg_v}']")
            page.wait_for_timeout(150)
        page.click("#eRun")
        page.wait_for_function("() => (document.querySelector('#eStatus')?.textContent || '').includes('CRN paths')", timeout=15000)

        # 6. Interactive checks: Tab F Presets, Stale banner, Friendly infeasible badge
        page.click("button[data-tab='secF']")
        page.wait_for_timeout(300)
        page.click("button[data-preset='zero_procurement']")
        page.wait_for_timeout(900)
        if "Zero procurement" not in (page.locator("#fZeroNote").text_content() or ""):
            failures.append("Tab F zero procurement explanation missing.")
        page.fill("#fBudget", "999")
        page.wait_for_timeout(150)
        if not page.locator("#fStaleBanner").is_visible():
            failures.append("Tab F stale banner did not appear.")
        page.click("button[data-preset='infeasible_scenario']")
        page.wait_for_timeout(1100)
        dg_txt = page.locator("#fDiagCard").text_content() or ""
        if "Proven Infeasible on Grid" not in dg_txt:
            failures.append(f"Tab F friendly infeasible badge missing: {dg_txt[:150]}")
        page.click("button[data-preset='moderate_budget']")
        page.wait_for_timeout(1100)

        # 7. Interactive checks: Tab G Refresh progress + "Not measured" guard + download endpoint
        page.click("button[data-tab='secG']")
        page.click("#gRefreshProg")
        page.wait_for_timeout(400)
        g_env = page.locator("#gEnvTable").text_content() or ""
        if "Not measured" not in g_env:
            failures.append("Tab G missing 'Not measured' guard for unmeasured resource fields.")
        dl_status = page.evaluate("() => fetch('/api/download/phase6d_attribution').then(r => r.status)")
        if dl_status != 200:
            failures.append(f"Download JSON endpoint returned HTTP {dl_status}")

        # 8. Responsive overflow sweep across ALL 7 widths × ALL 7 tabs
        for w in WIDTHS:
            page.set_viewport_size({"width": w, "height": 900})
            page.wait_for_timeout(150)
            for t_id in TABS:
                page.click(f"button[data-tab='{t_id}']")
                page.wait_for_timeout(200)
                dims = page.evaluate("""() => ({
                    sw: document.documentElement.scrollWidth,
                    cw: document.documentElement.clientWidth
                })""")
                ov = dims["sw"] > dims["cw"] + 1
                width_results.append({"width": w, "tab": t_id, "sw": dims["sw"], "cw": dims["cw"], "overflow": ov})
                if ov:
                    failures.append(f"OVERFLOW {w}px {t_id}: {dims['sw']} > {dims['cw']}")
            if w == 768:
                page.click("button[data-tab='secE']")
                page.wait_for_timeout(300)
                page.screenshot(path=str(OUT_DIR / "secE_768.png"), full_page=True)
            if w == 390:
                for t_id, fn in [("secD", "secD_390.png"), ("secG", "secG_390.png")]:
                    page.click(f"button[data-tab='{t_id}']")
                    page.wait_for_timeout(300)
                    page.screenshot(path=str(OUT_DIR / fn), full_page=True)

        # Simulated 125% & 150% zoom
        for z_pct, vw, vh in [(125, 1093, 720), (150, 911, 600)]:
            page.set_viewport_size({"width": vw, "height": vh})
            for t_id in ("secB", "secD", "secE", "secG"):
                page.click(f"button[data-tab='{t_id}']")
                page.wait_for_timeout(220)
                sw = page.evaluate("document.documentElement.scrollWidth")
                cw = page.evaluate("document.documentElement.clientWidth")
                ov = sw > cw + 1
                width_results.append({"width": f"zoom_{z_pct}%({vw})", "tab": t_id, "sw": sw, "cw": cw, "overflow": ov})
                if ov:
                    failures.append(f"ZOOM {z_pct}% OVERFLOW {t_id}: {sw} > {cw}")

        browser.close()

    report = {
        "console_errors": console_errors,
        "failures": failures,
        "total_checks": len(width_results),
        "overflow_count": sum(1 for r in width_results if r["overflow"]),
        "overflow_checks": width_results,
    }
    Path("artifacts/benchmarks/phase6e_chrome_e2e.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Phase 6E E2E: {len(width_results)} viewport×tab checks | overflows={report['overflow_count']} | console_errors={len(console_errors)} | failures={len(failures)}")
    if console_errors:
        print("CONSOLE ERRORS:", console_errors)
    if failures:
        print("FAILURES:", failures)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
