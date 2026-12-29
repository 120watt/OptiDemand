"""Reusable 90-combination responsive & theme visual matrix verifier for OptiDemand.

Runs against a built `frontend/dist/` served via a multi-threaded SPA server
and an API backend URL (live local instance or isolated test instance).
Checks viewport overflow, nested unintended overflow, console errors, page errors,
HTTP >= 400 responses, canvas rendering, and saves optional screenshots outside Git.

Usage:
    python scripts/verify_visual_matrix.py --api-base http://127.0.0.1:8000 \
        --out-dir /tmp/optidemand-visual-matrix
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import socketserver
import threading
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
VIEWPORTS = [(1920, 1080), (1366, 768), (768, 1024), (390, 844), (360, 800)]
THEMES = ["light", "dark"]
TOUR_KEY = "optidemand.walkthrough.completed.v1"


class _ThreadedSpaServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _make_handler(dist_dir: Path):
    class SpaHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            clean = self.path.split("?", 1)[0].lstrip("/")
            if clean and not (dist_dir / clean).is_file() and not clean.startswith("api/"):
                self.path = "/index.html"
            return super().do_GET()

        def log_message(self, format: str, *args) -> None:
            pass

    return functools.partial(SpaHandler, directory=str(dist_dir))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist-dir", default=str(REPO_ROOT / "frontend" / "dist"))
    ap.add_argument("--api-base", default="http://127.0.0.1:8000")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--channel", default="chrome")
    ap.add_argument("--use-bundled-c34", action="store_true")
    args = ap.parse_args()

    dist_dir = Path(args.dist_dir).resolve()
    if not (dist_dir / "index.html").is_file():
        raise SystemExit(f"Missing built frontend at {dist_dir / 'index.html'}")

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    api_base = args.api_base.rstrip("/")
    ds_payload = json.loads(urllib.request.urlopen(f"{api_base}/api/v1/datasets", timeout=5).read())
    items = ds_payload.get("items", [])
    if not items:
        raise SystemExit("No datasets available at API backend; upload sample dataset first.")
    sample_id = next((x["id"] for x in items if "Sample" in x["name"]), items[0]["id"])

    attr_override = None
    fs_override = None
    if args.use_bundled_c34:
        summary_dir = REPO_ROOT / "benchmarks" / "m5_summary"
        attr_override = json.dumps(
            {
                "available": True,
                "artifact_source": "bundled_summary",
                "data": json.loads((summary_dir / "c34_attribution_summary.json").read_text("utf-8")),
            }
        )
        fs_override = json.dumps(
            {
                "available": True,
                "artifact_source": "bundled_summary",
                "data": json.loads((summary_dir / "c34_full30k_112d_summary.json").read_text("utf-8")),
            }
        )

    routes = [
        ("overview", f"/?dataset={sample_id}"),
        ("datasets", "/datasets"),
        ("forecasting", f"/forecasting?dataset={sample_id}"),
        ("inventory", f"/inventory?dataset={sample_id}"),
        ("risk", f"/risk?dataset={sample_id}"),
        ("optimizer", f"/optimizer?dataset={sample_id}"),
        ("benchmarks", "/benchmarks"),
        ("faq", "/faq"),
        ("help", "/help"),
    ]

    httpd = _ThreadedSpaServer(("127.0.0.1", 0), _make_handler(dist_dir))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    failures: list[str] = []
    nested_overflows: list[str] = []
    console_errs: list[str] = []
    http_errs: list[str] = []
    page_errs: list[str] = []
    zero_canvases: list[str] = []
    passed = 0
    total = 0

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel=args.channel) if args.channel else p.chromium.launch()
            for theme in THEMES:
                for w, h in VIEWPORTS:
                    ctx = browser.new_context(viewport={"width": w, "height": h})
                    ctx.add_init_script(
                        f"localStorage.setItem('theme', '{theme}');"
                        f"localStorage.setItem('{TOUR_KEY}', '1');"
                    )
                    page = ctx.new_page()

                    def handle_route(r):
                        url = r.request.url
                        if "/api/v1/" not in url:
                            r.continue_()
                            return
                        rel = url.split("/api/v1/", 1)[1]
                        if attr_override and rel.startswith("benchmarks/m5/attribution"):
                            r.fulfill(status=200, content_type="application/json", body=attr_override)
                            return
                        if fs_override and rel.startswith("benchmarks/m5/full-scale"):
                            r.fulfill(status=200, content_type="application/json", body=fs_override)
                            return
                        try:
                            resp = urllib.request.urlopen(f"{api_base}/api/v1/{rel}", timeout=10)
                            r.fulfill(
                                status=resp.status,
                                content_type=resp.headers.get("Content-Type", "application/json"),
                                body=resp.read(),
                            )
                        except urllib.error.HTTPError as exc:
                            r.fulfill(status=exc.code, body=exc.read())
                        except Exception as exc:
                            r.fulfill(status=502, body=str(exc))

                    page.route("**/api/v1/**", handle_route)
                    page.on(
                        "console",
                        lambda m: console_errs.append(m.text) if m.type == "error" else None,
                    )
                    page.on("pageerror", lambda e: page_errs.append(str(e)))
                    page.on(
                        "response",
                        lambda resp: http_errs.append(f"{resp.status} {resp.url}")
                        if resp.status >= 400
                        else None,
                    )

                    for rname, rpath in routes:
                        total += 1
                        key = f"{rname}_{theme}_{w}x{h}"
                        c_before, h_before, p_before = len(console_errs), len(http_errs), len(page_errs)
                        page.goto(f"http://127.0.0.1:{port}{rpath}", wait_until="networkidle")
                        page.wait_for_timeout(350)
                        metrics = page.evaluate(
                            """() => {
                                const doc = document.documentElement;
                                const bodyTheme = doc.dataset.theme || '';
                                const nested = [];
                                for (const el of document.querySelectorAll('.card, .stack, section, main')) {
                                    const cs = getComputedStyle(el);
                                    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
                                    if (el.clientWidth > 0 && el.scrollWidth > el.clientWidth + 2) {
                                        if (cs.overflowX === 'auto' || cs.overflowX === 'scroll') continue;
                                        nested.push(`${el.tagName}.${(el.className || '').toString().trim().split(/\\s+/)[0]}:${el.scrollWidth}>${el.clientWidth}`);
                                    }
                                }
                                const badCanvas = [];
                                for (const c of document.querySelectorAll('canvas')) {
                                    const rect = c.getBoundingClientRect();
                                    if (rect.width === 0 || rect.height === 0) badCanvas.push(`${rect.width}x${rect.height}`);
                                }
                                const hScrollTables = [];
                                for (const t of document.querySelectorAll('.table-scroll')) {
                                    if (t.clientWidth > 0 && t.scrollWidth > t.clientWidth + 4) {
                                        hScrollTables.push(`${t.scrollWidth}>${t.clientWidth}`);
                                    }
                                }
                                return {
                                    sw: doc.scrollWidth,
                                    cw: doc.clientWidth,
                                    theme: bodyTheme,
                                    nested: nested.slice(0, 5),
                                    badCanvas,
                                    hScrollTables,
                                };
                            }"""
                        )
                        ok = True
                        if metrics["theme"] != theme:
                            failures.append(f"{key}: theme mismatch ({metrics['theme']} != {theme})")
                            ok = False
                        if metrics["sw"] > metrics["cw"]:
                            failures.append(f"{key}: viewport overflow {metrics['sw']}>{metrics['cw']}")
                            ok = False
                        if metrics["nested"]:
                            msg = f"{key}: nested overflow {metrics['nested']}"
                            nested_overflows.append(msg)
                            failures.append(msg)
                            ok = False
                        if metrics["badCanvas"]:
                            msg = f"{key}: zero-size canvas {metrics['badCanvas']}"
                            zero_canvases.append(msg)
                            failures.append(msg)
                            ok = False
                        if len(console_errs) > c_before or len(http_errs) > h_before or len(page_errs) > p_before:
                            failures.append(
                                f"{key}: runtime errors (console={len(console_errs) - c_before}, http={len(http_errs) - h_before}, page={len(page_errs) - p_before})"
                            )
                            ok = False
                        if ok:
                            passed += 1

                        if out_dir and (
                            (rname == "overview" and w in (768, 1920) and theme == "light")
                            or (rname == "datasets" and w in (360, 1366) and theme == "dark")
                            or (rname == "benchmarks" and w in (768, 1366) and theme in ("light", "dark"))
                            or (rname == "forecasting" and w == 1366 and theme == "dark")
                            or (rname == "faq" and w == 360 and theme == "light")
                        ):
                            page.screenshot(path=str(out_dir / f"{key}.png"), full_page=True)
                    ctx.close()
            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()

    report = {
        "total_attempted": total,
        "passed": passed,
        "failed": total - passed,
        "failures": failures,
        "nested_overflows": nested_overflows,
        "zero_canvases": zero_canvases,
        "console_errors": console_errs,
        "http_errors": http_errs,
        "page_errors": page_errs,
    }
    if out_dir:
        (out_dir / "matrix_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if not (failures or nested_overflows or zero_canvases or page_errs or http_errs or console_errs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
