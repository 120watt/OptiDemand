"""Frozen M5 mini benchmark. Run from repository root."""

import csv
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil

from optidemand.api.services import forecasting as f

models = [
    "last_value_naive",
    "seasonal_naive_7",
    "moving_average_28",
    "croston_sba",
    "tsb_intermittent",
    "seasonal_tsb_7",
    "xgb_tweedie",
    "lgbm_tweedie",
]


def sample():
    rows = []
    with open("data/raw/m5/sales_train_evaluation.csv", encoding="utf8") as file:
        for row in csv.DictReader(file):
            if row["store_id"] in ("CA_1", "TX_1", "WI_1"):
                rows.append(
                    [
                        row["store_id"],
                        row["item_id"],
                        row["cat_id"],
                        *[int(row[f"d_{d}"]) for d in range(1438, 1942)],
                    ]
                )
    df = pd.DataFrame(rows)
    freq = (df.iloc[:, 3:367] > 0).mean(axis=1)
    meta = df.iloc[:, :3].copy()
    meta["regime"] = pd.cut(freq, [-1, 0.25, 0.75, 1], labels=False)
    ids = meta.groupby([0, "regime"]).sample(n=12, random_state=11).index
    y = df.loc[ids].iloc[:, 3:].to_numpy(float)
    groups = pd.factorize(meta.loc[ids, 0] + meta.loc[ids, 2])[0]
    dates = pd.date_range("2011-01-29", periods=1941)[-504:].strftime("%Y-%m-%d").tolist()
    return f.CustomPanel(meta.loc[ids], dates, y, np.ones_like(y, bool), np.ones_like(y), groups)


def run(panel, name):
    if name.startswith("lgb"):
        import lightgbm as lgb
    records = []
    errors = {}
    for t in range(364, 477, 28):
        start = perf_counter()
        if name.endswith("tweedie"):
            sku, origin, step = np.indices(
                (len(panel.meta_df), len(range(28, t - 27, 7)), 28)
            ).reshape(3, -1)
            origin = 28 + 7 * origin
            x = f._direct_features(panel, sku, origin, step + 1)
            y = panel.sales_wide[sku, origin + step]
            if name.startswith("xgb"):
                dm = f.xgb.DMatrix(x, label=y, feature_names=f.LGBM_CUSTOM_FEATURES, nthread=2)
                model = f.xgb.train(
                    dict(
                        objective="reg:tweedie",
                        tweedie_variance_power=1.2,
                        learning_rate=0.05,
                        max_depth=4,
                        min_child_weight=10,
                        tree_method="hist",
                        seed=11,
                        nthread=2,
                    ),
                    dm,
                    80,
                )
                predict = f._predict_xgb_origin
            else:
                model = lgb.train(
                    dict(
                        objective="tweedie",
                        tweedie_variance_power=1.2,
                        learning_rate=0.05,
                        num_leaves=15,
                        verbosity=-1,
                        seed=11,
                        num_threads=2,
                    ),
                    lgb.Dataset(x, label=y, feature_name=f.LGBM_CUSTOM_FEATURES),
                    80,
                )
                predict = f._predict_lgbm_origin
            trained = perf_counter()
            pred = predict(model, panel, t, 28)
            end = perf_counter()
            size = (
                len(model.save_raw(raw_format="json"))
                if name.startswith("xgb")
                else len(model.model_to_string().encode())
            )
            del model
        else:
            trained = start
            pred = f._predict_baseline_model(name, panel, t, 28)
            end = perf_counter()
            size = 0
        for h in (7, 14, 28):
            p = pred[:, :h]
            actual = panel.sales_wide[:, t : t + h]
            e = p - actual
            if h in errors:
                radius = np.quantile(np.concatenate(errors[h]), 0.9, axis=0)
                delta = e.sum(axis=1)
                records.append(
                    dict(
                        model=name,
                        origin=t,
                        h=h,
                        wmape=abs(e).sum() / actual.sum(),
                        mae=abs(e).mean(),
                        rmse=np.sqrt((e**2).mean()),
                        bias=e.sum() / actual.sum(),
                        coverage=(abs(e) <= radius).mean(),
                        cost=np.maximum(delta, -5 * delta).sum(),
                        train_s=trained - start,
                        infer_ms=1000 * (end - trained),
                        bytes=size,
                    )
                )
            errors.setdefault(h, []).append(abs(e))
    if sys.platform == "win32":
        peak = psutil.Process().memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    return [dict(r, peak_bytes=peak) for r in records]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with np.load(sys.argv[2], allow_pickle=False) as data:
            y = data["sales"]
            panel = f.CustomPanel(
                pd.DataFrame(index=range(len(y))),
                data["dates"].tolist(),
                y,
                np.ones_like(y, bool),
                np.ones_like(y),
                data["groups"],
            )
        print(json.dumps(run(panel, sys.argv[1])))
    else:
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "panel.npz"
            panel = sample()
            np.savez(path, sales=panel.sales_wide, dates=panel.dates, groups=panel.group_codes)
            results = []
            for m in models:
                results.extend(
                    json.loads(subprocess.check_output([sys.executable, __file__, m, str(path)]))
                )
                print(m, flush=True)
            pd.DataFrame(results).to_csv("docs/mini_results.csv", index=False)
