"""Deterministic container smoke test for OptiDemand Docker Compose stacks.

Verifies Nginx proxy routing, SPA deep links, container-mode boundaries, bundled C34 benchmarks,
CSV & Parquet import, dataset versioning, training, forecasts + intervals, explainability,
inventory recommend, simulation, Monte Carlo, HiGHS optimization, CSV/JSON export, optional
multi-project isolation (`--other-base-url`), and restart/recreate persistence (`--check-restart`).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]


def _req(
    method: str,
    url: str,
    *,
    json_body: dict | None = None,
    raw_body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> tuple[int, bytes, dict[str, str]]:
    hdrs = dict(headers or {})
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    else:
        data = raw_body
    req = Request(url, data=data, headers=hdrs, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except HTTPError as err:
        return err.code, err.read(), {k.lower(): v for k, v in err.headers.items()}


def _multipart_upload(
    url: str,
    filename: str,
    file_bytes: bytes,
    name: str,
    *,
    content_type: str = "text/csv",
    dataset_id: str | None = None,
) -> tuple[int, dict]:
    boundary = "----OptiDemandSmokeBoundary"
    parts = [
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="name"\r\n\r\n{name}\r\n'.encode(),
    ]
    if dataset_id:
        parts.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="dataset_id"\r\n\r\n{dataset_id}\r\n'.encode(),
            ]
        )
    parts.extend(
        [
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode(),
            f"Content-Type: {content_type}\r\n\r\n".encode(),
            file_bytes,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    st, raw, _ = _req(
        "POST",
        url,
        raw_body=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    return st, json.loads(raw.decode("utf-8"))


def _wait_ready(base: str, timeout_sec: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            st_h, _, _ = _req("GET", f"{base}/healthz", timeout=5)
            st_r, raw_r, _ = _req("GET", f"{base}/api/v1/ready", timeout=5)
            if st_h == 200 and st_r == 200 and json.loads(raw_r.decode()).get("status") == "ready":
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"Container stack at {base} did not become ready within {timeout_sec}s.")


def _check_restart(args: argparse.Namespace, base: str, dataset_id: str) -> None:
    """Pin Compose interpolation and check the running stack around each transition."""
    env = os.environ.copy()
    for key, value in (
        ("OPTIDEMAND_API_IMAGE", args.api_image),
        ("OPTIDEMAND_WEB_IMAGE", args.web_image),
        ("OPTIDEMAND_WEB_PORT", args.web_port),
    ):
        if value is not None:
            env[key] = str(value)

    command = ["docker", "compose"]
    if args.project_name:
        command.extend(["-p", args.project_name])
    if args.compose_file:
        command.extend(["-f", args.compose_file])

    def output(*cmd: str) -> str:
        return subprocess.run(
            cmd, cwd=REPO_ROOT, env=env, check=True, stdout=subprocess.PIPE, text=True
        ).stdout.strip()

    # Never print the rendered config, which can contain production credentials.
    services = json.loads(output(*command, "config", "--format", "json"))["services"]
    expected = {}
    for service, reference in (("api", args.expected_api_image), ("web", args.expected_web_image)):
        image = services[service]["image"]
        if env.get(f"OPTIDEMAND_{service.upper()}_IMAGE", image) != image:
            raise RuntimeError(f"Compose config mismatch for {service} image: {image}")
        image_id = output("docker", "image", "inspect", "--format", "{{.Id}}", image)
        if reference and reference != image:
            wanted = reference
            if not reference.startswith("sha256:"):
                wanted = output("docker", "image", "inspect", "--format", "{{.Id}}", reference)
            if image_id != wanted:
                raise RuntimeError(f"Compose config mismatch for {service}: {image_id} != {wanted}")
        expected[service] = image_id

    url = urlsplit(base)
    port = str(url.port or (443 if url.scheme == "https" else 80))
    bindings = services["web"]["ports"]
    if (
        env.get("OPTIDEMAND_WEB_PORT", port) != port
        or len(bindings) != 1
        or str(bindings[0]["target"]) != "8080"
        or str(bindings[0]["published"]) != port
        or bindings[0].get("host_ip") != "127.0.0.1"
    ):
        raise RuntimeError(f"Compose config mismatch for web port: expected {port}, got {bindings}")
    expected["web binding"] = f"{bindings[0]['host_ip']}:{port}"

    def verify_running(stage: str) -> None:
        actual = {}
        for service in ("api", "web"):
            ids = output(*command, "ps", "-q", service).splitlines()
            if len(ids) != 1:
                raise RuntimeError(f"{stage}: expected one running {service}, found {len(ids)}")
            actual[service] = output("docker", "inspect", "--format", "{{.Image}}", ids[0])
        actual["web binding"] = output(*command, "port", "web", "8080")
        if actual != expected:
            raise RuntimeError(f"{stage}: expected {expected}, got {actual}")
        print(f"[PASS] {stage}: {actual}")

    dataset = f"{base}/api/v1/datasets/{dataset_id}"
    verify_running("before stop/start")
    output(*command, "stop")
    output(*command, "start")
    verify_running("after stop/start")
    _wait_ready(base)
    status, _, _ = _req("GET", dataset)
    if status != 200:
        raise RuntimeError(f"Dataset not available after stop/start: HTTP {status}")
    print("[PASS] Dataset persists across stop/start")

    verify_running("before recreation")
    output(*command, "up", "-d", "--force-recreate", "--no-build", "--pull", "never")
    verify_running("after recreation")
    _wait_ready(base)
    status, raw, _ = _req("GET", f"{dataset}/models")
    if status != 200 or len(json.loads(raw)) < 2:
        raise RuntimeError(f"Models missing after recreation: HTTP {status}")
    print("[PASS] Models persist across container recreation")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--other-base-url", default="", help="Optional second project URL to assert volume isolation.")
    ap.add_argument("--project-name", default="", help="Compose project name for restart/recreate checks.")
    ap.add_argument("--compose-file", help="Compose file relative to the project root.")
    ap.add_argument("--api-image")
    ap.add_argument("--web-image")
    ap.add_argument("--web-port", type=int)
    ap.add_argument("--expected-api-image", help="Expected local API image reference or ID.")
    ap.add_argument("--expected-web-image", help="Expected local web image reference or ID.")
    ap.add_argument("--check-restart", action="store_true")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    api = f"{base}/api/v1"

    def assert_ok(label: str, cond: bool, detail: object = "") -> None:
        print(f"[{'PASS' if cond else 'FAIL'}] {label}: {detail}")
        if not cond:
            raise SystemExit(1)

    t0 = time.perf_counter()
    _wait_ready(base)
    print(f"[INFO] Stack ready in {time.perf_counter() - t0:.2f}s")

    # 1. Health & SPA deep links
    st, raw, _ = _req("GET", f"{base}/healthz")
    assert_ok("Web /healthz", st == 200 and b"ok" in raw, st)
    for route in ("/", "/datasets", "/forecasting", "/inventory", "/optimizer", "/faq", "/help", "/settings", "/missing-route"):
        st_p, html, _ = _req("GET", f"{base}{route}")
        assert_ok(f"SPA deep link {route}", st_p == 200 and b"<!doctype html>" in html.lower(), st_p)

    # 2. Container-mode local dataset safety & bundled C34 benchmarks
    st_loc, loc_raw, _ = _req("GET", f"{api}/datasets/local")
    loc = json.loads(loc_raw.decode())
    assert_ok(
        "Local discovery container_mode=true",
        st_loc == 200 and loc.get("container_mode") is True and loc.get("arbitrary_paths_allowed") is False,
        loc.get("local_dir"),
    )

    st_attr, attr_raw, _ = _req("GET", f"{api}/benchmarks/m5/attribution")
    attr = json.loads(attr_raw.decode())
    assert_ok(
        "Bundled C34 attribution served on clean container",
        st_attr == 200 and attr.get("data", {}).get("headline_reduction_pct") == -41.8,
        attr.get("artifact_source"),
    )
    st_fs, fs_raw, _ = _req("GET", f"{api}/benchmarks/m5/full-scale")
    fs = json.loads(fs_raw.decode())
    assert_ok(
        "Bundled C34 full-scale served on clean container",
        st_fs == 200
        and fs.get("data", {}).get("aggregated_lost_sales_112d", {}).get("snaive7_rss_eoq", {}).get("total_relevant_cost") == 457680.69,
        fs.get("artifact_source"),
    )

    # 3. Upload sample CSV + version 2 + Parquet import
    sample_csv = REPO_ROOT / "samples" / "custom_retail_sample.csv"
    csv_bytes = sample_csv.read_bytes()
    st_u, ds = _multipart_upload(f"{api}/datasets/upload", sample_csv.name, csv_bytes, "Docker Smoke Retail")
    assert_ok("Sample CSV upload (201)", st_u == 201 and "id" in ds, f"rows={ds.get('latest_version', {}).get('row_count')}")
    ds_id = ds["id"]

    st_v2, ds_v2 = _multipart_upload(
        f"{api}/datasets/upload",
        sample_csv.name,
        csv_bytes,
        "Docker Smoke Retail",
        dataset_id=ds_id,
    )
    assert_ok("Dataset version v2 created", st_v2 == 201 and ds_v2.get("current_version") == 2, ds_v2.get("current_version"))

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        tbl = pa.table(
            {
                "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
                "store_id": ["S1", "S1", "S1", "S1"],
                "item_id": ["P1", "P1", "P1", "P1"],
                "units_sold": [2, 4, 3, 5],
            }
        )
        buf = io.BytesIO()
        pq.write_table(tbl, buf)
        st_pq, pq_ds = _multipart_upload(
            f"{api}/datasets/upload",
            "smoke.parquet",
            buf.getvalue(),
            "Docker Smoke Parquet",
            content_type="application/octet-stream",
        )
        assert_ok("Parquet import (201)", st_pq == 201 and pq_ds.get("latest_version", {}).get("row_count") == 4, st_pq)
    except ImportError:
        print("[SKIP] PyArrow not installed on host runner; Parquet import skipped.")

    # Verify arbitrary host path blocked
    st_bad, _, _ = _req("POST", f"{api}/datasets/local/register", json_body={"path": "/etc/passwd"})
    assert_ok("Arbitrary path registration blocked (403)", st_bad == 403, st_bad)

    # 4. Multi-project volume isolation check (Project B must NOT see Project A's datasets)
    if args.other_base_url:
        other_api = f"{args.other_base_url.rstrip('/')}/api/v1"
        _wait_ready(args.other_base_url.rstrip("/"))
        st_b, b_raw, _ = _req("GET", f"{other_api}/datasets")
        b_ids = {d["id"] for d in json.loads(b_raw.decode()).get("items", [])}
        assert_ok("Multi-project isolation (B does not see A)", st_b == 200 and ds_id not in b_ids, f"b_count={len(b_ids)}")

    # 5. Train models, forecasts, intervals, explainability, recommend, simulate, MC, optimize, exports
    st_t, _, _ = _req(
        "POST",
        f"{api}/datasets/{ds_id}/train",
        json_body={"models": ["seasonal_naive_7", "lgbm_tweedie"], "horizon_days": 14, "validation_days": 14, "num_boost_round": 40},
        timeout=120,
    )
    assert_ok("Model training succeeds", st_t == 200, st_t)

    st_fc, fc_raw, _ = _req("GET", f"{api}/datasets/{ds_id}/forecasts?model_name=lgbm_tweedie&horizon_days=14")
    fc = json.loads(fc_raw.decode())
    assert_ok("Forecasts + calibrated intervals returned", st_fc == 200 and fc.get("direct_horizon_intervals_available") is True, fc.get("calibrated_interval_days"))

    st_ex, ex_raw, _ = _req("GET", f"{api}/datasets/{ds_id}/explain")
    ex = json.loads(ex_raw.decode())
    assert_ok("Explainability TreeSHAP returned", st_ex == 200 and ex.get("available") is True, ex.get("method"))

    st_rec, rec_raw, _ = _req("POST", f"{api}/datasets/{ds_id}/inventory/recommend", json_body={"model_name": "lgbm_tweedie"})
    assert_ok("Inventory recommend succeeds", st_rec == 200 and "recommended_order_qty" in json.loads(rec_raw.decode()), st_rec)

    st_sim, _, _ = _req("POST", f"{api}/datasets/{ds_id}/inventory/simulate", json_body={"model_name": "lgbm_tweedie", "eval_days": 14})
    assert_ok("Inventory simulation succeeds", st_sim == 200, st_sim)

    st_mc, _, _ = _req("POST", f"{api}/datasets/{ds_id}/inventory/monte-carlo", json_body={"model_name": "lgbm_tweedie", "n_paths": 100})
    assert_ok("Monte Carlo succeeds", st_mc == 200, st_mc)

    st_opt, opt_raw, _ = _req("POST", f"{api}/datasets/{ds_id}/inventory/optimize", json_body={"budget": 250, "max_skus": 12, "model_name": "lgbm_tweedie"})
    opt = json.loads(opt_raw.decode())
    assert_ok("Budget optimizer feasible", st_opt == 200 and opt.get("solution_available") is True, opt.get("feasibility_status"))

    rid = opt["result_id"]
    st_csv, csv_raw, _ = _req("GET", f"{api}/exports/{rid}?fmt=csv&mode=actionable")
    assert_ok("Exported CSV returned", st_csv == 200 and b"order_qty" in csv_raw, f"bytes={len(csv_raw)}")
    st_js, js_raw, _ = _req("GET", f"{api}/exports/{rid}?fmt=json&mode=actionable")
    assert_ok("Exported JSON returned", st_js == 200 and json.loads(js_raw.decode()).get("result_id") == rid, st_js)

    # 6. Restart & container-recreation persistence checks (volumes preserved!)
    if args.check_restart:
        _check_restart(args, base, ds_id)

    print("CONTAINER SMOKE TEST: ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
