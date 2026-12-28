"""Real headless Chrome Playwright E2E test & AFTER screenshot suite for Phase 6D."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8768/"
OUT_DIR = Path("artifacts/eval/phase6d_screenshots")
WIDTHS = (1920, 1600, 1366, 1280, 1024, 768, 390)
TABS = ("secA", "secB", "secC", "secD", "secE", "secF", "secG")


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
        page.wait_for_timeout(1500)

        # 1. Check sticky header opacity & z-index on Section A
        th_style = page.evaluate("""() => {
            const th = document.querySelector('#ovTable thead th');
            if (!th) return null;
            const cs = getComputedStyle(th);
            return {bg: cs.backgroundColor, pos: cs.position, z: cs.zIndex};
        }""")
        print("Sticky TH style:", th_style)
        if not th_style or "rgba" in th_style["bg"] or th_style["pos"] != "sticky" or int(th_style["z"] or 0) < 3:
            failures.append(f"Sticky header failed check: {th_style}")

        # 2. Capture AFTER screenshots at 1366px across key tabs
        page.screenshot(path=str(OUT_DIR / "after_secA_1366.png"), full_page=True)
        for tab_id, shot_name in [("secD", "after_secD_1366.png"), ("secF", "after_secF_1366.png")]:
            page.click(f"button[data-tab='{tab_id}']")
            page.wait_for_timeout(1000)
            page.screenshot(path=str(OUT_DIR / shot_name), full_page=True)

        # 3. Verify Section F presets: zero, infeasible, and stale-state behavior!
        page.click("button[data-tab='secF']")
        page.wait_for_timeout(600)
        page.click("button[data-preset='zero_procurement']")
        page.wait_for_timeout(1000)
        z_txt = page.locator("#fZeroNote").text_content() or ""
        if "Zero procurement" not in z_txt:
            failures.append("Zero procurement explanation missing.")
        page.screenshot(path=str(OUT_DIR / "after_secF_zero_1366.png"), full_page=True)

        # Test stale-state marker on input change
        page.fill("#fBudget", "999")
        page.wait_for_timeout(200)
        stale_vis = page.locator("#fStaleBanner").is_visible()
        if not stale_vis:
            failures.append("Stale banner did not appear after editing budget.")

        # Test infeasible scenario preset
        page.click("button[data-preset='infeasible_scenario']")
        page.wait_for_timeout(1200)
        diag_vis = page.locator("#fDiagCard").is_visible()
        diag_txt = page.locator("#fDiagCard").text_content() or ""
        if not diag_vis or "proven_infeasible_on_grid" not in diag_txt:
            failures.append(f"Infeasibility diagnostic card failed: vis={diag_vis} txt={diag_txt[:120]}")
        page.screenshot(path=str(OUT_DIR / "after_secF_infeasible_1366.png"), full_page=True)

        # Restore moderate preset for clean responsive sweep
        page.click("button[data-preset='moderate_budget']")
        page.wait_for_timeout(1200)

        # Verify zero-overflow across ALL 7 widths and ALL 7 tabs
        for w in WIDTHS:
            page.set_viewport_size({"width": w, "height": 900})
            page.wait_for_timeout(180)
            for t_id in TABS:
                page.click(f"button[data-tab='{t_id}']")
                page.wait_for_timeout(220)
                dims = page.evaluate("""() => ({
                    sw: document.documentElement.scrollWidth,
                    cw: document.documentElement.clientWidth,
                    charts: Array.from(document.querySelectorAll('section.tab.active .chart')).map(el => ({
                        id: el.id, w: Math.round(el.getBoundingClientRect().width), h: Math.round(el.getBoundingClientRect().height)
                    }))
                })""")
                ov = dims["sw"] > dims["cw"] + 1
                width_results.append({"width": w, "tab": t_id, "sw": dims["sw"], "cw": dims["cw"], "overflow": ov})
                if ov:
                    failures.append(f"OVERFLOW {w}px {t_id}: scrollWidth={dims['sw']} > clientWidth={dims['cw']}")
                for ch in dims["charts"]:
                    if ch["id"] and ch["w"] < 150 and w >= 768:
                        failures.append(f"Collapsed chart {ch['id']} at {w}px {t_id}: {ch}")
            if w == 768:
                page.click("button[data-tab='secF']")
                page.wait_for_timeout(350)
                page.screenshot(path=str(OUT_DIR / "after_secF_768.png"), full_page=True)
            if w == 390:
                page.click("button[data-tab='secA']")
                page.wait_for_timeout(350)
                page.screenshot(path=str(OUT_DIR / "after_secA_390.png"), full_page=True)

        # 4. Simulated browser zoom 125% (1093x720) & 150% (911x600) from 1366 base
        for z_pct, vw, vh in [(125, 1093, 720), (150, 911, 600)]:
            page.set_viewport_size({"width": vw, "height": vh})
            for t_id in ("secA", "secD", "secF"):
                page.click(f"button[data-tab='{t_id}']")
                page.wait_for_timeout(250)
                sw = page.evaluate("document.documentElement.scrollWidth")
                cw = page.evaluate("document.documentElement.clientWidth")
                if sw > cw + 1:
                    failures.append(f"ZOOM {z_pct}% OVERFLOW {t_id}: {sw} > {cw}")
                width_results.append({"width": f"zoom_{z_pct}%({vw})", "tab": t_id, "sw": sw, "cw": cw, "overflow": sw > cw + 1})

        # 5. Live Monte Carlo button smoke test
        page.set_viewport_size({"width": 1366, "height": 900})
        page.click("button[data-tab='secE']")
        page.click("#eRun")
        page.wait_for_function(
            "() => (document.querySelector('#eStatus')?.textContent || '').includes('CRN paths')",
            timeout=15000,
        )
        mc_st = page.locator("#eStatus").text_content() or ""
        if "CRN paths" not in mc_st:
            failures.append(f"Live MC failed: {mc_st}")

        browser.close()

    # Save audit JSON
    report = {
        "console_errors": console_errors,
        "failures": failures,
        "overflow_checks": width_results,
        "total_checks": len(width_results),
        "overflow_count": sum(1 for r in width_results if r["overflow"]),
    }
    Path("artifacts/benchmarks/phase6d_chrome_e2e.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"E2E checks: {len(width_results)} viewport×tab checks | overflows={report['overflow_count']} | console_errors={len(console_errors)} | failures={len(failures)}")
    if console_errors:
        print("CONSOLE ERRORS:", console_errors)
    if failures:
        print("FAILURES:", failures)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
