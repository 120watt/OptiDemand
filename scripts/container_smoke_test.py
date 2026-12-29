"""Deterministic container smoke test for OptiDemand Docker Compose stacks.

Verifies Nginx proxy routing, SPA deep links, container-mode boundaries, bundled C34 benchmarks,
CSV & Parquet import, dataset versioning, training, forecasts + intervals, explainability,
inventory recommend, simulation, Monte Carlo, HiGHS optimization, CSV/JSON export, optional
multi-project isolation (`--other-base-url`), and restart/recreate persistence (`--check-restart`).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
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


def _check_restart(
    args: argparse.Namespace,
    base: str,
    dataset_id: str,
    baseline_forecast: dict | None = None,
) -> None:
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

    if baseline_forecast is not None:
        st_fc, fc_raw, _ = _req(
            "GET",
            f"{dataset}/forecasts?model_name=xgb_tweedie&horizon_days=14"
            f"&store_id={baseline_forecast['store_id']}&item_id={baseline_forecast['item_id']}",
        )
        after_fc = json.loads(fc_raw.decode())
        after_series = after_fc.get("series")
        after_sku = after_series[0] if isinstance(after_series, list) and after_series else {}
        after_pts = after_sku.get("point_forecast")
        if (
            st_fc != 200
            or not all(isinstance(after_fc.get(k), str) and after_fc[k] for k in ("model_artifact_id", "artifact_sha256", "manifest_sha256"))
            or after_fc["model_artifact_id"] != baseline_forecast["model_artifact_id"]
            or after_fc["artifact_sha256"] != baseline_forecast["artifact_sha256"]
            or after_fc["manifest_sha256"] != baseline_forecast["manifest_sha256"]
            or after_sku.get("store_id") != baseline_forecast["store_id"]
            or after_sku.get("item_id") != baseline_forecast["item_id"]
            or not isinstance(after_pts, list)
            or len(after_pts) != 14
            or not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in after_pts)
            or after_pts != baseline_forecast["point_forecast"]
        ):
            raise RuntimeError("Forecast artifact or deterministic output drifted after recreation.")
        print("[PASS] Deterministic forecast identity & values match after recreation")

    if getattr(args, "other_base_url", ""):
        other_api = f"{args.other_base_url.rstrip('/')}/api/v1"
        st_b, b_raw, _ = _req("GET", f"{other_api}/datasets")
        b_payload = json.loads(b_raw.decode())
        items = b_payload.get("items")
        if st_b != 200 or not isinstance(items, list) or any(d.get("id") == dataset_id for d in items):
            raise RuntimeError(f"Multi-project isolation violated after recreation: {dataset_id} in B")
        st_b_get, _, _ = _req("GET", f"{other_api}/datasets/{dataset_id}")
        if st_b_get != 404:
            raise RuntimeError(f"Expected 404 for Project A dataset in Project B after recreation, got {st_b_get}")
        print("[PASS] Project B remains isolated after Project A recreation")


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

    # Verify arbitrary host path blocked (derive path syntax from server local_dir, not runner OS!)
    server_local_dir = str(loc.get("local_dir") or "")
    server_is_windows = ("\\" in server_local_dir) or (len(server_local_dir) >= 2 and server_local_dir[1] == ":")
    outside_path = r"C:\Windows\System32\drivers\etc\hosts" if server_is_windows else "/etc/passwd"
    st_bad, bad_raw, _ = _req("POST", f"{api}/datasets/local/register", json_body={"path": outside_path})
    bad_code = json.loads(bad_raw.decode()).get("error", {}).get("code") if bad_raw else None
    assert_ok(
        "Arbitrary path registration blocked (403 path_outside_allowed_dir)",
        st_bad == 403 and bad_code == "path_outside_allowed_dir",
        f"status={st_bad}, code={bad_code}",
    )

    # 4. Multi-project volume isolation check (Project B must NOT see Project A's datasets)
    if getattr(args, "other_base_url", ""):
        other_api = f"{args.other_base_url.rstrip('/')}/api/v1"
        _wait_ready(args.other_base_url.rstrip("/"))
        st_b, b_raw, _ = _req("GET", f"{other_api}/datasets")
        b_payload = json.loads(b_raw.decode())
        b_items = b_payload.get("items")
        st_b_get, _, _ = _req("GET", f"{other_api}/datasets/{ds_id}")
        assert_ok(
            "Multi-project isolation (B excludes A & returns 404)",
            st_b == 200
            and isinstance(b_items, list)
            and all(d.get("id") != ds_id for d in b_items)
            and st_b_get == 404,
            f"b_count={len(b_items) if isinstance(b_items, list) else 'invalid'}, get={st_b_get}",
        )

    # 5. Train models, forecasts, intervals, explainability, recommend, simulate, MC, optimize, exports
    st_t, _, _ = _req(
        "POST",
        f"{api}/datasets/{ds_id}/train",
        json_body={"models": ["seasonal_naive_7", "xgb_tweedie"], "horizon_days": 14, "validation_days": 14, "num_boost_round": 40},
        timeout=120,
    )
    assert_ok("Model training succeeds", st_t == 200, st_t)

    st_fc, fc_raw, _ = _req("GET", f"{api}/datasets/{ds_id}/forecasts?model_name=xgb_tweedie&horizon_days=14")
    fc = json.loads(fc_raw.decode())
    fc_series = fc.get("series")
    fc_ids_ok = all(
        isinstance(fc.get(k), str) and bool(fc[k])
        for k in ("model_artifact_id", "artifact_sha256", "manifest_sha256")
    )
    lead_sku = fc_series[0] if isinstance(fc_series, list) and fc_series else {}
    lead_pts = lead_sku.get("point_forecast")
    assert_ok(
        "Forecasts + calibrated intervals + populated artifact IDs",
        st_fc == 200
        and fc.get("direct_horizon_intervals_available") is True
        and fc_ids_ok
        and isinstance(lead_pts, list)
        and len(lead_pts) == 14
        and all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in lead_pts)
        and bool(lead_sku.get("store_id"))
        and bool(lead_sku.get("item_id")),
        fc.get("calibrated_interval_days"),
    )
    lead_store, lead_item = lead_sku["store_id"], lead_sku["item_id"]
    baseline_fc = {
        "store_id": lead_store,
        "item_id": lead_item,
        "model_artifact_id": fc["model_artifact_id"],
        "artifact_sha256": fc["artifact_sha256"],
        "manifest_sha256": fc["manifest_sha256"],
        "point_forecast": lead_pts,
    }

    st_ex, ex_raw, _ = _req("GET", f"{api}/datasets/{ds_id}/explain")
    ex = json.loads(ex_raw.decode())
    assert_ok(
        "Explainability TreeSHAP returned (XGBoost native)",
        st_ex == 200 and ex.get("available") is True and ex.get("method") == "xgboost_native_gain_and_pred_contribs",
        ex.get("method"),
    )

    rec_params = {"min_order_qty": 2, "case_pack_size": 2, "max_storage_capacity": 500}
    st_rec, rec_raw, _ = _req(
        "POST",
        f"{api}/datasets/{ds_id}/inventory/recommend",
        json_body={
            "model_name": "xgb_tweedie",
            "store_id": lead_store,
            "item_id": lead_item,
            "current_inventory": 10,
            "params": rec_params,
        },
    )
    rec = json.loads(rec_raw.decode())
    rec_q = float(rec.get("plan", {}).get("recommended_order_qty", -1))
    assert_ok(
        "Inventory recommend schema, identity & constraints",
        st_rec == 200
        and rec.get("model_name") == "xgb_tweedie"
        and rec.get("store_id") == lead_store
        and rec.get("item_id") == lead_item
        and math.isfinite(rec_q)
        and rec_q >= 0
        and abs(rec_q - round(rec_q)) < 1e-9
        and (rec_q == 0 or (rec_q >= 2 and int(round(rec_q)) % 2 == 0))
        and (10 + rec_q <= 500 + 1e-9),
        f"q={rec_q}, model={rec.get('model_name')}",
    )

    st_sim, _, _ = _req("POST", f"{api}/datasets/{ds_id}/inventory/simulate", json_body={"model_name": "xgb_tweedie", "eval_days": 14})
    assert_ok("Inventory simulation succeeds", st_sim == 200, st_sim)

    st_mc, mc_raw, _ = _req(
        "POST",
        f"{api}/datasets/{ds_id}/inventory/monte-carlo",
        json_body={
            "model_name": "xgb_tweedie",
            "store_id": lead_store,
            "item_id": lead_item,
            "n_paths": 100,
            "seed": 42,
        },
    )
    mc = json.loads(mc_raw.decode())
    mc_block = mc.get("monte_carlo", {})
    mc_policies = mc_block.get("policies", {})
    expected_policies = {"seasonal_naive_7", "lgbm_forecast_driven", "ss_policy"}
    mc_valid = st_mc == 200 and mc_block.get("n_paths") == 100 and set(mc_policies) == expected_policies
    if mc_valid:
        for _pname, ps in mc_policies.items():
            costs_ok = all(
                isinstance(ps.get(k), (int, float)) and math.isfinite(float(ps[k]))
                for k in ("mean_relevant_cost", "p50_cost", "p95_cost", "mean_holding_cost", "mean_ordering_cost", "mean_shortage_cost")
            )
            mf_present = "mean_fill_rate" in ps
            mf = ps.get("mean_fill_rate")
            vp = ps.get("valid_fill_paths")
            zp = ps.get("zero_demand_paths")
            counts_ok = (
                isinstance(vp, int) and not isinstance(vp, bool)
                and isinstance(zp, int) and not isinstance(zp, bool)
                and vp >= 0 and zp >= 0 and vp + zp == 100
            )
            fill_ok = counts_ok and mf_present and (
                (vp == 0 and mf is None)
                or (vp > 0 and isinstance(mf, (int, float)) and math.isfinite(float(mf)) and 0.0 <= float(mf) <= 1.0)
            )
            if not (ps.get("n_paths") == 100 and costs_ok and fill_ok):
                mc_valid = False
                break
    assert_ok("Monte Carlo paths, finite costs, fill bounds & policies", mc_valid, sorted(mc_policies))

    # Zero-demand MC semantics check (fill rate must be explicit None, exact policy set, valid counts)
    zero_lines = ["date,store_id,item_id,units_sold,unit_price"]
    for day in range(1, 32):
        zero_lines.append(f"2026-01-{day:02d},Z1,Z_SKU,0,10.0")
    st_z, z_ds = _multipart_upload(f"{api}/datasets/upload", "zero_sales_smoke.csv", "\n".join(zero_lines).encode(), "Smoke Zero Demand")
    assert_ok("Zero-demand CSV upload (201)", st_z == 201 and "id" in z_ds, st_z)
    st_zmc, zmc_raw, _ = _req(
        "POST",
        f"{api}/datasets/{z_ds['id']}/inventory/monte-carlo",
        json_body={"store_id": "Z1", "item_id": "Z_SKU", "n_paths": 20, "seed": 42, "current_inventory": 0},
    )
    zmc_pols = json.loads(zmc_raw.decode()).get("monte_carlo", {}).get("policies", {})
    zmc_ok = (
        st_zmc == 200
        and set(zmc_pols) == expected_policies
        and all(
            ps.get("n_paths") == 20
            and ps.get("zero_demand_paths") == 20
            and ps.get("valid_fill_paths") == 0
            and "mean_fill_rate" in ps
            and ps["mean_fill_rate"] is None
            for ps in zmc_pols.values()
        )
    )
    assert_ok("Monte Carlo zero-demand semantics (fill_rate=None)", zmc_ok, sorted(zmc_pols))

    opt_budget = 250.0
    opt_cap = 500.0
    st_opt, opt_raw, _ = _req(
        "POST",
        f"{api}/datasets/{ds_id}/inventory/optimize",
        json_body={
            "budget": opt_budget,
            "total_capacity": opt_cap,
            "max_skus": 12,
            "model_name": "xgb_tweedie",
            "params": {"min_order_qty": 2, "case_pack_size": 2},
        },
    )
    opt = json.loads(opt_raw.decode())
    assert_ok("Budget optimizer feasible", st_opt == 200 and opt.get("solution_available") is True, opt.get("feasibility_status"))

    rid = opt["result_id"]
    st_csv, csv_raw, _ = _req("GET", f"{api}/exports/{rid}?fmt=csv&mode=actionable")
    reader = csv.DictReader(io.StringIO(csv_raw.decode("utf-8")))
    required_cols = {"result_id", "export_mode", "model_name", "store_id", "item_id", "opening_inventory", "order_qty", "unit_cost"}
    headers_ok = required_cols.issubset(set(reader.fieldnames or ()))
    csv_rows = list(reader) if headers_ok else []
    opt_recs = {(r["store_id"], r["item_id"]): float(r["order_qty"]) for r in opt.get("recommendations", [])}
    csv_recs = {(r["store_id"], r["item_id"]): float(r["order_qty"]) for r in csv_rows} if headers_ok else {}
    total_q = sum(float(r["order_qty"]) for r in csv_rows)
    spend_tol = max(1e-4, total_q * 0.0001)  # 4-decimal CSV rounding on unit_cost
    recomputed_spend = sum(float(r["order_qty"]) * float(r["unit_cost"]) for r in csv_rows)
    recomputed_units = sum(float(r["opening_inventory"]) + float(r["order_qty"]) for r in csv_rows)
    milp_spend = float(opt["optimization"]["methods"]["milp_highs"]["budget_utilized"])
    csv_ok = (
        st_csv == 200
        and headers_ok
        and len(csv_rows) == len(opt_recs) > 0
        and csv_recs == opt_recs
        and all(
            r.get("result_id") == rid
            and r.get("export_mode") == "ACTIONABLE"
            and r.get("model_name") == "xgb_tweedie"
            and (float(r["order_qty"]) == 0.0 or (float(r["order_qty"]) >= 2.0 - 1e-6 and abs(float(r["order_qty"]) / 2.0 - round(float(r["order_qty"]) / 2.0)) < 1e-6))
            for r in csv_rows
        )
        and recomputed_spend <= opt_budget + spend_tol
        and abs(recomputed_spend - milp_spend) <= max(0.05, spend_tol)
        and recomputed_units <= opt_cap + 1e-4
    )
    assert_ok(
        "Exported CSV matches optimization ID, SKU rows, spend, capacity, MOQ & pack",
        csv_ok,
        f"rows={len(csv_rows)}, spend={recomputed_spend:.2f} vs milp={milp_spend:.2f}, tol={spend_tol:.4f}, units={recomputed_units:.1f}",
    )
    st_js, js_raw, _ = _req("GET", f"{api}/exports/{rid}?fmt=json&mode=actionable")
    assert_ok("Exported JSON returned", st_js == 200 and json.loads(js_raw.decode()).get("result_id") == rid, st_js)

    # 6. Restart & container-recreation persistence checks (volumes preserved!)
    if args.check_restart:
        _check_restart(args, base, ds_id, baseline_forecast=baseline_fc)

    print("CONTAINER SMOKE TEST: ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
