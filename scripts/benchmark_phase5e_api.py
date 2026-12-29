"""Checkpoint 5E: Isolated multi-size backend API performance & memory benchmark.

Measures upload, EDA, /skus search, forecast retrieval, inventory recommend,
policy simulation, Monte Carlo, and HiGHS MILP on isolated temporary databases
for:
  - Small sample (samples/custom_retail_sample.csv: 1,918 rows)
  - 10,000 rows (100 SKUs x 100 days)
  - 100,000 rows (500 SKUs x 200 days)

Never touches user data on port 8000 or frozen M5 artifacts.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from fastapi.testclient import TestClient

from optidemand.api.app import create_app
from optidemand.api.settings import APISettings

SAMPLE_CSV = Path("samples/custom_retail_sample.csv")
OUT_PATH = Path("artifacts/benchmarks/phase5e_api_scaling.json")


def _generate_csv(path: Path, n_skus: int, n_days: int, seed: int = 123) -> Path:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D").strftime("%Y-%m-%d").to_numpy()
    stores = np.array([f"STORE_{i % 5:02d}" for i in range(n_skus)])
    items = np.array([f"SKU_{i:04d}" for i in range(n_skus)])
    cats = np.array(["BEVERAGES", "SNACKS", "PANTRY", "DAIRY"])[np.arange(n_skus) % 4]
    prices = np.round(rng.uniform(3.0, 25.0, size=n_skus), 2)

    df = pd.DataFrame({
        "date": np.tile(dates, n_skus),
        "store_id": np.repeat(stores, n_days),
        "item_id": np.repeat(items, n_days),
        "category": np.repeat(cats, n_days),
        "units_sold": rng.poisson(lam=np.repeat(rng.uniform(0.8, 6.0, size=n_skus), n_days)),
        "unit_price": np.repeat(prices, n_days),
    })
    df.to_csv(path, index=False)
    return path


def _time_ms(fn, reps: int = 3) -> dict[str, float]:
    times: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "cold_ms": round(times[0], 2),
        "warm_median_ms": round(statistics.median(times[1:] if len(times) > 1 else times), 2),
        "max_ms": round(max(times), 2),
    }


def _bench_size(label: str, csv_path: Path, run_lgbm: bool, opt_skus: int) -> dict:
    proc = psutil.Process(os.getpid())
    ram_before_gb = psutil.virtual_memory().available / (1024**3)
    rss_start_mb = proc.memory_info().rss / (1024**2)

    with tempfile.TemporaryDirectory(prefix=f"od_bench_{label}_", ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        settings = APISettings(
            environment="test",
            database_url=f"sqlite:///{(tmp / 'bench.db').as_posix()}",
            storage_dir=tmp / "storage",
            enable_dispatcher=False,
            auto_migrate=True,
            max_upload_bytes=50 * 1024 * 1024,
            max_csv_rows=500_000,
        )
        raw_bytes = csv_path.read_bytes()
        with TestClient(create_app(settings)) as cl:
            t0 = time.perf_counter()
            up = cl.post(
                "/api/v1/datasets/upload",
                files={"file": (csv_path.name, raw_bytes, "text/csv")},
                data={"name": f"Bench {label}"},
            )
            upload_ms = (time.perf_counter() - t0) * 1000.0
            assert up.status_code == 201, up.text
            ds_id = up.json()["id"]
            n_rows = up.json()["latest_version"]["row_count"]
            n_series = up.json()["latest_version"]["unique_series_count"]

            eda_t = _time_ms(lambda: assert_ok(cl.get(f"/api/v1/datasets/{ds_id}/eda")))
            sku_t = _time_ms(lambda: assert_ok(cl.get(f"/api/v1/datasets/{ds_id}/skus", params={"q": "SKU_0", "limit": 25})))

            models = ["seasonal_naive_7", "moving_average_28", "seasonal_tsb_7"]
            if run_lgbm:
                models.append("lgbm_tweedie")
            t0 = time.perf_counter()
            tr = cl.post(
                f"/api/v1/datasets/{ds_id}/train",
                json={"models": models, "horizon_days": 14, "validation_days": 14, "num_boost_round": 40, "run_async": False},
            )
            train_ms = (time.perf_counter() - t0) * 1000.0
            assert tr.status_code == 200, tr.text

            fc_t = _time_ms(lambda: assert_ok(cl.get(f"/api/v1/datasets/{ds_id}/forecasts", params={"horizon_days": 14, "limit": 10})))
            rec_t = _time_ms(lambda: assert_ok(cl.post(f"/api/v1/datasets/{ds_id}/inventory/recommend", json={})))
            sim_t = _time_ms(lambda: assert_ok(cl.post(f"/api/v1/datasets/{ds_id}/inventory/simulate", json={"eval_days": 14})), reps=2)
            mc_t = _time_ms(lambda: assert_ok(cl.post(f"/api/v1/datasets/{ds_id}/inventory/monte-carlo", json={"n_paths": 100})), reps=2)
            opt_t = _time_ms(lambda: assert_ok(cl.post(f"/api/v1/datasets/{ds_id}/inventory/optimize", json={"budget": 500.0, "max_skus": opt_skus})), reps=2)

    rss_end_mb = proc.memory_info().rss / (1024**2)
    ram_after_gb = psutil.virtual_memory().available / (1024**3)
    return {
        "label": label,
        "rows": n_rows,
        "series": n_series,
        "csv_kb": round(csv_path.stat().st_size / 1024, 1),
        "upload_ms": round(upload_ms, 2),
        "eda": eda_t,
        "skus_search": sku_t,
        "train_models": models,
        "train_ms": round(train_ms, 2),
        "forecasts": fc_t,
        "recommend": rec_t,
        "simulate_14d": sim_t,
        "monte_carlo_100": mc_t,
        "optimize_milp": {"max_skus": opt_skus, **opt_t},
        "rss_start_mb": round(rss_start_mb, 1),
        "rss_end_mb": round(rss_end_mb, 1),
        "avail_ram_before_gb": round(ram_before_gb, 2),
        "avail_ram_after_gb": round(ram_after_gb, 2),
    }


def assert_ok(resp):
    assert resp.status_code == 200, f"{resp.status_code}: {resp.text[:200]}"
    return resp


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="od_gen_", ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        c10k = _generate_csv(tmp / "retail_10k.csv", n_skus=100, n_days=100, seed=101)
        c100k = _generate_csv(tmp / "retail_100k.csv", n_skus=500, n_days=200, seed=202)
        results = [
            _bench_size("sample_1.9k", SAMPLE_CSV, run_lgbm=True, opt_skus=12),
            _bench_size("synthetic_10k", c10k, run_lgbm=True, opt_skus=50),
            _bench_size("synthetic_100k", c100k, run_lgbm=False, opt_skus=50),
        ]

    payload = {
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "cpu_count_physical": psutil.cpu_count(logical=False),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "note": (
            "Online custom-dataset FastAPI benchmarks on isolated SQLite WAL instances. "
            "Distinct from offline 59.18M-row M5 DuckDB/Parquet research pipeline. "
            "LightGBM omitted on 100k synchronous inline benchmark (use async job worker for large training)."
        ),
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
