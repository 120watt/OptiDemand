"""Phase 5B corrected interactive Manual Checkpoint 2B dashboard builder (100% offline)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import plotly
import polars as pl

from optidemand.data.config import DataPipelineConfig
from optidemand.evaluation.metrics import compute_demand_regimes_origin, load_store_meta_and_wide

ALL_STORES = ("CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3")

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "ewm_28": "Exp. Moving Avg (28d)",
    "ewm_7": "Exp. Moving Avg (7d)",
    "nonzero_mean_expanding": "Hist. Mean Non-Zero Sale",
    "nonzero_std_expanding": "Hist. Std Non-Zero Sale",
    "item_global_rmean_28_h": "Cross-Store Item Avg (28d)",
    "item_idx": "Product ID (Categorical)",
    "store_idx": "Store ID (Categorical)",
    "dept_idx": "Department ID",
    "cat_idx": "Category ID",
    "state_idx": "State ID",
    "rmean_56": "Rolling Mean (56d)",
    "rmean_28": "Rolling Mean (28d)",
    "rmean_14": "Rolling Mean (14d)",
    "rmean_7": "Rolling Mean (7d)",
    "rmed_28": "Rolling Median (28d)",
    "rstd_28": "Rolling Std Dev (28d)",
    "rstd_7": "Rolling Std Dev (7d)",
    "rmin_28": "Rolling Min (28d)",
    "rmax_28": "Rolling Max (28d)",
    "dow_rmean_4w": "Same-Weekday Avg (4w)",
    "lag_h_0": "Latest Known Sale (at Cutoff)",
    "lag_h_1": "Lag +1d (before Cutoff)",
    "lag_h_7": "Lag +7d (before Cutoff)",
    "lag_h_14": "Lag +14d (before Cutoff)",
    "lag_h_28": "Lag +28d (before Cutoff)",
    "lag_h_56": "Lag +56d (before Cutoff)",
    "causal_adi": "Hist. Avg Demand Interval (ADI)",
    "causal_cv2": "Hist. Squared CV (CV²)",
    "zero_rate_28": "Zero-Sales Rate (28d)",
    "zero_rate_expanding": "Hist. Zero-Sales Rate",
    "days_since_last_sale": "Days Since Last Sale",
    "consec_zeros_at_origin": "Consecutive Zeros (at Cutoff)",
    "dow_cos": "Day-of-Week Cycle (cos)",
    "dow_sin": "Day-of-Week Cycle (sin)",
    "month_cos": "Month Cycle (cos)",
    "month_sin": "Month Cycle (sin)",
    "wday": "Day of Week (1–7)",
    "dom": "Day of Month (1–31)",
    "month": "Month (1–12)",
    "quarter": "Quarter (1–4)",
    "is_weekend": "Weekend Flag",
    "is_event_day": "Calendar Event Flag",
    "event_type_1_code": "Event Type (Categorical)",
    "event_name_1_code": "Event Name (Categorical)",
    "snap_active": "State SNAP Active Flag",
    "price_at_origin": "Observed Price (at Cutoff)",
    "price_avail_at_origin": "Price Available Flag",
    "price_pct_chg_7d": "Price % Change (7d)",
    "price_pct_chg_28d": "Price % Change (28d)",
    "price_rel_exp_mean": "Price vs Hist. Mean",
    "price_discount_flag": "Observed Price Drop Flag",
    "days_since_price_chg": "Days Since Price Change",
    "store_rmean_7_h": "Store Avg Sales (7d)",
    "store_rmean_28_h": "Store Avg Sales (28d)",
    "state_rmean_28_h": "State Avg Sales (28d)",
    "cat_store_rmean_28_h": "Store-Category Avg (28d)",
    "dept_store_rmean_28_h": "Store-Dept Avg (28d)",
    "trend_7_28": "Short vs Mid Trend (7d−28d)",
    "trend_28_56": "Mid vs Long Trend (28d−56d)",
    "age_days_at_origin": "Listing Age Days (at Cutoff)",
    "history_len_at_origin": "Active History Days (at Cutoff)",
    "has_prior_sale_at_origin": "Prior Sale Flag (at Cutoff)",
    "cold_start_group": "History Group (at Cutoff)",
}


def build_checkpoint2b_dashboard(cfg: DataPipelineConfig) -> Path:
    """Build the corrected Phase 5B interactive evaluation dashboard (no modifications to Phase 5 reports)."""
    holdout_rep = json.loads((cfg.benchmarks_dir / "phase5_final_holdout_report.json").read_text(encoding="utf-8"))
    pre_rep = json.loads((cfg.benchmarks_dir / "phase5_pre_holdout_report.json").read_text(encoding="utf-8"))
    f4_full = json.loads((cfg.benchmarks_dir / "phase4b_full_10store_training.json").read_text(encoding="utf-8"))
    hurdle_rep = json.loads((cfg.benchmarks_dir / "phase5b_hurdle_and_stsb.json").read_text(encoding="utf-8"))
    gru_ab = json.loads((cfg.benchmarks_dir / "phase5b_gru_ablation.json").read_text(encoding="utf-8"))
    bias_rep = json.loads((cfg.benchmarks_dir / "phase5b_bias_calibration_ensemble.json").read_text(encoding="utf-8"))
    bus_rep = json.loads((cfg.benchmarks_dir / "phase5b_business_cumulative_eval.json").read_text(encoding="utf-8"))
    qcal_rep = json.loads((cfg.benchmarks_dir / "phase5b_probabilistic_calibration.json").read_text(encoding="utf-8"))

    # Load preserved holdout prediction arrays (READ-ONLY)
    pdir = cfg.root / "artifacts" / "predictions"
    lgb_h = np.load(pdir / "lgbm_direct_holdout_point.npy")
    q_h = np.load(pdir / "lgbm_h28_holdout_quantiles_fixed.npy")
    sn_h = np.load(pdir / "snaive7_holdout.npy")
    tsb_h = np.load(pdir / "tsb_holdout.npy")
    ma_h = np.load(pdir / "phase5b_ma28_holdout.npy")
    cro_h = np.load(pdir / "phase5b_croston_holdout.npy")
    sba_h = np.load(pdir / "phase5b_sba_holdout.npy")
    gru_idx = np.load(cfg.root / "artifacts" / "models" / "gru_sample" / "sample_indices.npy")
    gru_h600 = np.load(pdir / "phase5b_gru_holdout_600.npy")
    gru_map = {int(si): gru_h600[k] for k, si in enumerate(gru_idx)}

    meta_df, sales_all, _, active_all = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir, cfg.dataset.dim_items_parquet, cfg.dataset.dim_stores_parquet, max_d_num=1941
    )
    regimes = compute_demand_regimes_origin(sales_all[:, :1913], active_all[:, :1913])
    cal_df = (
        pl.read_parquet(cfg.dataset.dim_calendar_parquet)
        .filter((pl.col("d_num") >= 1858) & (pl.col("d_num") <= 1941))
        .sort("d_num")
    )
    dates_84 = [str(d) for d in cal_df["date"].to_list()]

    # Curate ~80 real series: per store include 4 regimes + top seller + 3 GRU-evaluated SKUs
    rng = np.random.default_rng(11)
    picked: set[int] = set()
    gru_set = set(int(x) for x in gru_idx)
    for sid in ALL_STORES:
        st_idx = np.flatnonzero((meta_df["store_id"] == sid).to_numpy())
        for reg_name in ("Smooth", "Erratic", "Intermittent", "Lumpy"):
            pool = st_idx[regimes[st_idx] == reg_name]
            if len(pool) > 0:
                picked.add(int(rng.choice(pool)))
        picked.add(int(st_idx[np.argmax(np.sum(sales_all[st_idx, :1913], axis=1))]))
        st_gru = [int(i) for i in st_idx if int(i) in gru_set]
        if st_gru:
            for gi in rng.choice(st_gru, size=min(3, len(st_gru)), replace=False):
                picked.add(int(gi))

    series_payload: list[dict[str, Any]] = []
    for i in sorted(picked):
        item_entry: dict[str, Any] = {
            "store": str(meta_df.iloc[i]["store_id"]),
            "item": str(meta_df.iloc[i]["item_id"]),
            "cat": str(meta_df.iloc[i]["cat_id"]),
            "dept": str(meta_df.iloc[i]["dept_id"]),
            "regime": str(regimes[i]),
            "has_gru": i in gru_map,
            "hist56": [int(x) for x in sales_all[i, 1857:1913]],
            "actual28": [int(x) for x in sales_all[i, 1913:1941]],
            "lgbm": [round(float(x), 3) for x in lgb_h[i]],
            "snaive": [round(float(x), 3) for x in sn_h[i]],
            "ma28": [round(float(x), 3) for x in ma_h[i]],
            "tsb": [round(float(x), 3) for x in tsb_h[i]],
            "croston": [round(float(x), 3) for x in cro_h[i]],
            "sba": [round(float(x), 3) for x in sba_h[i]],
            "gru600": [round(float(x), 3) for x in gru_map[i]] if i in gru_map else None,
            "lgbm_p10": [round(float(x), 3) for x in q_h[i, :, 0]],
            "lgbm_p50": [round(float(x), 3) for x in q_h[i, :, 1]],
            "lgbm_p90": [round(float(x), 3) for x in q_h[i, :, 2]],
        }
        series_payload.append(item_entry)

    # Enrich SHAP entries with readable names + preserved technical name
    shap_top15 = [
        {
            "raw": x["feature"],
            "label": FEATURE_DISPLAY_NAMES.get(x["feature"], x["feature"]),
            "val": x["mean_abs_shap"],
        }
        for x in pre_rep["explainability"]["mean_abs_shap_top20"][:15]
    ]

    plotly_js = (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text(encoding="utf-8")

    payload = {
        "dates84": dates_84,
        "series": series_payload,
        "holdout": holdout_rep,
        "shap15": shap_top15,
        "training_counts": {
            "lgbm_point_h28": f4_full["unique_active_training_rows_d1_1913"],
            "lgbm_quantiles_scope": "Recent 900 days/store (d_1014..d_1913, all 30,490 series)",
            "gru_scope": "600 stratified series (60/store, NOT full 59M rows)",
            "hurdle_scope": "3 representative stores (CA_1/TX_2/WI_2, 9,147 series, recent 900d)",
        },
        "hurdle": hurdle_rep,
        "gru_ablation": gru_ab,
        "bias_cal": bias_rep,
        "business": bus_rep,
        "qcal": qcal_rep,
        "replay": pre_rep["historical_replay_monitoring"],
    }

    data_json = json.dumps(payload)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>OptiDemand — Checkpoint 2B Evaluation Dashboard</title>
<style>
  :root {{ --bg:#f4f6f9; --card:#fff; --line:#e2e8f0; --text:#0f172a; --muted:#475569; --accent:#0f766e; --blue:#2563eb; --amber:#d97706; --red:#dc2626; --soft:#f8fafc; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  header {{ background:#0f172a; color:#fff; padding:20px 26px; border-bottom:4px solid var(--accent); }}
  header h1 {{ margin:0 0 4px; font-size:21px; }}
  header p {{ margin:0; color:#cbd5e1; font-size:12.5px; }}
  main {{ max-width:1460px; margin:16px auto; padding:0 16px 48px; }}
  .notice {{ background:#fffbeb; border-left:4px solid #f59e0b; padding:11px 14px; border-radius:6px; font-size:12.5px; margin-bottom:14px; }}
  .section-bar {{ background:#0f172a; color:#fff; padding:9px 14px; border-radius:8px; font-size:13.5px; font-weight:600; margin:22px 0 12px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; }}
  .section-bar span.tag {{ font-size:11px; background:rgba(255,255,255,0.14); padding:2px 8px; border-radius:99px; font-weight:500; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:11px; margin-bottom:14px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
  .kpi .lbl {{ font-size:11px; text-transform:uppercase; color:var(--muted); letter-spacing:0.03em; display:flex; align-items:center; gap:5px; }}
  .kpi .val {{ font-size:21px; font-weight:700; margin-top:2px; }}
  .kpi .sub {{ font-size:11.5px; color:var(--muted); margin-top:2px; }}
  .info {{ display:inline-flex; align-items:center; justify-content:center; width:15px; height:15px; border-radius:50%; background:#e2e8f0; color:#334155; font-size:10px; font-weight:700; cursor:help; flex-shrink:0; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:11px; background:var(--card); border:1px solid var(--line); border-radius:10px; padding:13px 15px; margin-bottom:12px; align-items:end; }}
  .ctrl label {{ display:block; font-size:11px; text-transform:uppercase; letter-spacing:0.03em; color:var(--muted); margin-bottom:4px; font-weight:600; }}
  .ctrl select {{ padding:6px 9px; border:1px solid #cbd5e1; border-radius:6px; font-size:12.5px; background:#fff; min-width:138px; max-width:260px; }}
  .ctrl-chk {{ display:flex; align-items:center; gap:6px; font-size:12px; color:#334155; padding:6px 0; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 18px; margin-bottom:14px; overflow-x:auto; }}
  .card h2 {{ margin:0 0 3px; font-size:15.5px; display:flex; align-items:center; gap:6px; flex-wrap:wrap; }}
  .subtext {{ font-size:12px; color:var(--muted); margin:0 0 10px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:14px; }}
  .grid4 {{ display:grid; grid-template-columns:repeat(2,1fr); gap:12px; margin-bottom:14px; }}
  @media (max-width:960px) {{ .grid2, .grid4 {{ grid-template-columns:1fr; }} }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ padding:6px 8px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }}
  th {{ background:var(--soft); font-weight:600; color:var(--muted); }}
  td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  tr.best td {{ background:#f0fdfa; font-weight:600; }}
  .badge {{ font-size:11px; padding:2px 7px; border-radius:99px; font-weight:600; }}
  .badge-warn {{ background:#fef3c7; color:#92400e; }}
  .badge-ok {{ background:#ccfbf1; color:#115e59; }}
  .badge-muted {{ background:#e2e8f0; color:#475569; }}
  details {{ background:var(--soft); border:1px solid var(--line); border-radius:8px; padding:10px 14px; margin-bottom:14px; font-size:12.5px; }}
  details summary {{ cursor:pointer; font-weight:600; color:#0f172a; }}
  .gloss-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:10px; margin-top:10px; }}
  .gloss-item {{ background:#fff; border:1px solid var(--line); border-radius:6px; padding:8px 10px; }}
  .gloss-item b {{ display:block; font-size:12px; color:var(--accent); }}
  .gloss-item code {{ font-size:11px; color:#334155; }}
</style>
<script>{plotly_js}</script>
</head>
<body>
<header>
  <h1>OptiDemand — Checkpoint 2B Engineering Evaluation Dashboard</h1>
  <p>Preserved Frozen Holdout (<code>d_1914..d_1941</code>, commit <code>505ba99</code>) strictly separated from Phase 5B Pre-Holdout Research (<code>Fold 4: d_1886..d_1913</code>) | 100% offline</p>
</header>
<main>
  <div class="notice">
    <strong>Integrity &amp; Scope Disclosure:</strong> Existing Phase 5 frozen holdout results are <strong>preserved unaltered</strong>.
    All Phase 5B experiments (Hurdle, Seasonal TSB, GRU 5-loss ablation, LightGBM bias calibration, ensemble weights, CQR) ran strictly on <strong>pre-holdout data (<code>d_1..d_1913</code>)</strong>.
    Training row counts reflect genuine observations per model: H28/H14/H7 point = <code>46,027,957</code> active pre-holdout rows; Quantiles = recent <code>900d/store</code>; Hurdle research = <code>900d × 3 stores</code>; GRU = <code>600 stratified series</code> (NOT 59M rows).
  </div>

  <details>
    <summary>Metric Education Guide &amp; Formulas (click to expand — hover any ⓘ badge for quick reference)</summary>
    <div class="gloss-grid">
      <div class="gloss-item"><b>MAE (units) — ↓ lower is better</b><code>mean(|ŷ − y|)</code><br/>Average daily absolute error in units.</div>
      <div class="gloss-item"><b>RMSE (units) — ↓ lower is better</b><code>√mean((ŷ − y)²)</code><br/>Penalizes large misses heavily; rewards unbiased mean forecasts.</div>
      <div class="gloss-item"><b>WMAPE (%) — ↓ lower is better</b><code>100 × Σ|ŷ − y| / Σ|y|</code><br/>Volume-weighted error percentage. Undefined (N/A) when actual sum is 0.</div>
      <div class="gloss-item"><b>WRMSSE — ↓ lower is better</b><code>mean_L1..L12 Σ w_i √(MSE_i / S_i)</code><br/>Official M5 12-level hierarchical metric scaled by training naive MSE &amp; revenue weights.</div>
      <div class="gloss-item"><b>Relative Bias (%) — → 0% is best</b><code>100 × Σ(ŷ − y) / Σ|y|</code><br/>Negative = under-forecast (stockout risk); positive = over-forecast (holding cost).</div>
      <div class="gloss-item"><b>Pinball Loss — ↓ lower is better</b><code>mean(max(q(y−ŷ), (q−1)(y−ŷ)))</code><br/>Proper scoring rule for quantile level <code>q</code>.</div>
      <div class="gloss-item"><b>Interval Coverage (%) — target 80%</b><code>mean(l ≤ y ≤ u)</code><br/>Inclusive empirical coverage. Discrete zero-inflated counts can exceed 80% when P10=0.</div>
      <div class="gloss-item"><b>Winkler Interval Score — ↓ lower is better</b><code>(u−l) + (2/α)(l−y)₊ + (2/α)(y−u)₊</code><br/>Balances sharpness (width) and tail misses jointly (α=0.20 for P10–P90).</div>
      <div class="gloss-item"><b>Why TSB is flat?</b><code>ŷ_{{t+h}} = p_t × z_t</code><br/>Standard TSB updates occurrence probability <code>p_t</code> and size <code>z_t</code> only when new data arrives; repeated across <code>h=1..28</code> without artificial noise.</div>
    </div>
  </details>

  <div class="section-bar">
    <span>Section A — Preserved Frozen Holdout Explorer (All 30,490 Series, d_1914..d_1941)</span>
    <span class="tag">Commit 505ba99 · Unaltered</span>
  </div>
  <div class="kpis" id="kpiRow"></div>

  <div class="controls">
    <div class="ctrl"><label>Store</label><select id="selStore"></select></div>
    <div class="ctrl"><label>Category</label><select id="selCat"></select></div>
    <div class="ctrl"><label>Demand Regime</label><select id="selRegime"></select></div>
    <div class="ctrl"><label>Product (Sampled Series)</label><select id="selProduct" style="min-width:230px"></select></div>
    <div class="ctrl"><label>Primary Model</label><select id="selModel"></select></div>
    <div class="ctrl"><label>Compare Baseline</label><select id="selCompare"></select></div>
    <div class="ctrl"><label>Horizon</label>
      <select id="selHorizon">
        <option value="28">28 Days</option>
        <option value="14">14 Days</option>
        <option value="7">7 Days</option>
      </select>
    </div>
    <div class="ctrl"><label>Sort Table By</label>
      <select id="selRank">
        <option value="rmse">RMSE (↓)</option>
        <option value="mae">MAE (↓)</option>
        <option value="wmape">WMAPE (↓)</option>
        <option value="abs_bias">|Bias| (↓)</option>
      </select>
    </div>
    <div class="ctrl-chk">
      <input type="checkbox" id="chkRefBand"/>
      <label for="chkRefBand" style="margin:0;cursor:pointer">Overlay LightGBM H28 P10–P90 reference</label>
    </div>
  </div>

  <section class="card">
    <h2 id="seriesTitle">SKU Forecast</h2>
    <p class="subtext" id="seriesMeta"></p>
    <div id="chartSeries" style="height:390px"></div>
    <h2 style="margin-top:14px;font-size:14px">Per-Product Model Comparison (No single model wins every SKU)</h2>
    <p class="subtext" id="skuNote"></p>
    <table id="tblSkuComp"></table>
  </section>

  <div class="card">
    <h2>Matched 600-Series Holdout Comparison — Independent Metric Axes <span class="badge badge-muted">SUBSET: 600 Series (16,800 obs)</span></h2>
    <p class="subtext">Each metric uses its own axis and unit so WMAPE (%) is never conflated with RMSE (units). Compare GRU honestly against LightGBM, TSB, and Seasonal Naive on identical SKUs.</p>
    <div class="grid4">
      <div id="chartM_wmape" style="height:260px"></div>
      <div id="chartM_rmse" style="height:260px"></div>
      <div id="chartM_mae" style="height:260px"></div>
      <div id="chartM_bias" style="height:260px"></div>
    </div>
  </div>

  <div class="grid2">
    <section class="card">
      <h2>Full 30,490-Series Holdout Leaderboard (WRMSSE) <span class="badge badge-ok">FULL SCALE</span></h2>
      <p class="subtext">Official 12-level M5 WRMSSE (42,840 series, coherence error = 0.0). Lower is better.</p>
      <table id="tblLeaderboard"></table>
    </section>
    <section class="card">
      <h2>Feature Attribution — Top 15 Mean |SHAP| (Readable Labels)</h2>
      <p class="subtext">LightGBM H28 TreeExplainer on 1,500 sampled rows across CA_1, TX_2, WI_2. Non-causal magnitude only (hover for exact technical name).</p>
      <div id="chartShap" style="height:440px"></div>
    </section>
  </div>

  <div class="section-bar">
    <span>Section B — Phase 5B Pre-Holdout Research Lab (Fold 4: d_1886..d_1913)</span>
    <span class="tag">Strictly Pre-Holdout · No Tuning on d_1914..d_1941</span>
  </div>

  <div class="grid2">
    <section class="card">
      <h2>Hurdle Model &amp; Seasonal TSB vs Baselines (3 States, 9,147 Series)</h2>
      <p class="subtext" id="hurdleMeta"></p>
      <table id="tblHurdle"></table>
      <div id="chartHurdleCal" style="height:250px;margin-top:10px"></div>
    </section>
    <section class="card">
      <h2>PyTorch GRU 5-Variant Loss &amp; Bias Ablation (600 Series, Fold 4)</h2>
      <p class="subtext">Diagnosing L1Loss median underforecasting (−29.5%) vs MSE, Huber, Poisson NLL, and Active-Window + Future Calendar/SNAP.</p>
      <div id="chartGruAbl" style="height:260px"></div>
      <table id="tblGruAbl" style="margin-top:8px"></table>
    </section>
  </div>

  <div class="grid2">
    <section class="card">
      <h2>LightGBM Bias Analysis &amp; Nested Calibration (Fold 3 → Fold 4)</h2>
      <p class="subtext">Corrections &amp; SLSQP non-negative ensemble weights fit strictly on Fold 3, evaluated out-of-sample on Fold 4 (CA_1/TX_2/WI_2).</p>
      <table id="tblCalEns"></table>
      <div id="chartBiasDow" style="height:250px;margin-top:10px"></div>
    </section>
    <section class="card">
      <h2>Probabilistic Calibration &amp; Zero-Inflation Audit (Fold 4)</h2>
      <p class="subtext">Why nominal 80% P10–P90 covers 88.1%: discrete zeros eliminate lower-tail misses. Winkler Interval Score evaluates width + misses jointly.</p>
      <table id="tblQCal"></table>
      <div id="chartQCal" style="height:250px;margin-top:10px"></div>
    </section>
  </div>

  <section class="card">
    <h2>Business-Level Cumulative Accuracy (ALL 30,490 Series, Fold 4 — Error of Aggregated Forecasts)</h2>
    <p class="subtext">Genuinely sums forecasts &amp; actuals across hierarchy levels and cumulative lead-time windows BEFORE computing WMAPE (%).</p>
    <table id="tblBusiness"></table>
  </section>
</main>
<script>
const D = {data_json};
const hLB = D.holdout.leaderboard_all10_holdout;
const lgbH = hLB.find(r => r.model === 'lgbm_store_direct_3bucket');
const imp = D.holdout.lgbm_improvement_vs_baselines;
const qH = D.holdout.quantiles_holdout_h28;

document.getElementById('kpiRow').innerHTML = [
  ['Active Train Rows (H28)', D.training_counts.lgbm_point_h28.toLocaleString(), 'Unique d_1..d_1913 (excl. pre-launch)'],
  ['Holdout WRMSSE (12-lvl)', lgbH.wrmsse.toFixed(4), `-${{imp.wrmsse_vs_seasonal_naive_pct}}% vs SNaive7 ↓`, 'Official M5 12-level metric'],
  ['Holdout WMAPE (%)', (lgbH.wmape*100).toFixed(2)+'%', `-${{imp.wmape_vs_tsb_pct}}% vs TSB ↓`, 'Volume-weighted error %'],
  ['Holdout RMSE (units)', lgbH.rmse.toFixed(4), `-${{imp.rmse_vs_tsb_pct}}% vs TSB ↓`, 'Penalizes large misses'],
  ['Holdout Rel. Bias (%)', (lgbH.pct_bias*100).toFixed(2)+'%', `h15–28: ${{(D.holdout.lgbm_holdout_horizons.h15_28.pct_bias*100).toFixed(2)}}%`, 'Negative = under-forecast'],
  ['P10–P90 Coverage', (qH.p10_p90_empirical_coverage*100).toFixed(1)+'%', `Target 80% | Width ${{qH.p10_p90_mean_width.toFixed(2)}}`, 'LightGBM H28 quantiles only'],
].map(([l,v,s,tip]) => `<div class="kpi"><div class="lbl">${{l}}${{tip ? `<span class="info" title="${{tip}}">i</span>` : ''}}</div><div class="val">${{v}}</div><div class="sub">${{s}}</div></div>`).join('');

const MODELS = [
  {{ key:'lgbm', label:'LightGBM Direct 3-Bucket', color:'#0f766e', note:'Tweedie p=1.2, native P10–P90 H28 quantiles' }},
  {{ key:'snaive', label:'Seasonal Naive (7d)', color:'#d97706', note:'Repeats matching weekday from week ending d_1913' }},
  {{ key:'ma28', label:'Moving Average (28d)', color:'#2563eb', note:'Trailing 28 active days mean (flat across horizon)' }},
  {{ key:'tsb', label:'TSB Intermittent', color:'#7c3aed', note:'Flat by definition: p_t × z_t held constant across horizon without new observations' }},
  {{ key:'croston', label:'Croston Classic', color:'#0891b2', note:'Flat intermittent demand ratio z_t / p_t' }},
  {{ key:'sba', label:'Croston SBA', color:'#be185d', note:'Bias-adjusted Croston (1 - α/2) × z_t / p_t' }},
  {{ key:'gru600', label:'PyTorch GRU (600-series subset)', color:'#dc2626', note:'Available only on the 600 stratified subset SKUs' }},
];
const modelByKey = Object.fromEntries(MODELS.map(m => [m.key, m]));

const selStore = document.getElementById('selStore');
const selCat = document.getElementById('selCat');
const selRegime = document.getElementById('selRegime');
const selProduct = document.getElementById('selProduct');
const selModel = document.getElementById('selModel');
const selCompare = document.getElementById('selCompare');
const selHorizon = document.getElementById('selHorizon');
const selRank = document.getElementById('selRank');
const chkRefBand = document.getElementById('chkRefBand');

const fillSel = (el, vals, allLabel) => {{
  el.innerHTML = (allLabel ? `<option value="ALL">${{allLabel}}</option>` : '') + vals.map(v => `<option value="${{v}}">${{v}}</option>`).join('');
}};
fillSel(selStore, [...new Set(D.series.map(s => s.store))].sort(), 'All Stores');
fillSel(selCat, [...new Set(D.series.map(s => s.cat))].sort(), 'All Categories');
fillSel(selRegime, [...new Set(D.series.map(s => s.regime))].sort(), 'All Regimes');

function syncModelOptions(s) {{
  const prevM = selModel.value || 'lgbm';
  const prevC = selCompare.value || 'snaive';
  selModel.innerHTML = MODELS.map(m => {{
    const disabled = (m.key === 'gru600' && !s.has_gru);
    return `<option value="${{m.key}}" ${{disabled ? 'disabled' : ''}} title="${{disabled ? 'GRU only evaluated on 600-series stratified subset' : m.note}}">${{m.label}}${{disabled ? ' (N/A for SKU)' : ''}}</option>`;
  }}).join('');
  selCompare.innerHTML = `<option value="none">None</option>` + MODELS.map(m => {{
    const disabled = (m.key === 'gru600' && !s.has_gru);
    return `<option value="${{m.key}}" ${{disabled ? 'disabled' : ''}}>${{m.label}}${{disabled ? ' (N/A)' : ''}}</option>`;
  }}).join('');
  selModel.value = (prevM === 'gru600' && !s.has_gru) ? 'lgbm' : (prevM || 'lgbm');
  selCompare.value = (prevC === 'gru600' && !s.has_gru) ? 'snaive' : (prevC || 'snaive');
}}

function refreshProducts() {{
  const filtered = D.series.filter(s =>
    (selStore.value === 'ALL' || s.store === selStore.value) &&
    (selCat.value === 'ALL' || s.cat === selCat.value) &&
    (selRegime.value === 'ALL' || s.regime === selRegime.value)
  );
  selProduct.innerHTML = filtered.map(s => `<option value="${{D.series.indexOf(s)}}">${{s.store}} | ${{s.item}} (${{s.regime}}${{s.has_gru ? ' · GRU✓' : ''}})</option>`).join('');
  if (filtered.length > 0) {{
    syncModelOptions(filtered[0]);
    renderSeries();
  }} else {{
    document.getElementById('seriesTitle').textContent = 'No matching SKUs for selected filters';
    document.getElementById('seriesMeta').textContent = 'Adjust Store, Category, or Demand Regime filters to view a series.';
    Plotly.purge('chartSeries');
    document.getElementById('tblSkuComp').innerHTML = '';
    document.getElementById('skuNote').textContent = '';
  }}
}}

function skuMetrics(yTrue, yPred) {{
  const n = yTrue.length;
  let absSum = 0, sqSum = 0, errSum = 0, actSum = 0, predSum = 0;
  for (let i = 0; i < n; i++) {{
    const e = yPred[i] - yTrue[i];
    absSum += Math.abs(e); sqSum += e*e; errSum += e; actSum += yTrue[i]; predSum += yPred[i];
  }}
  return {{
    mae: absSum / n,
    rmse: Math.sqrt(sqSum / n),
    wmape: actSum > 0 ? absSum / actSum : null,
    bias: errSum / n,
    abs_bias: Math.abs(errSum / n),
    act_sum: actSum,
    pred_sum: predSum,
    abs_err: absSum,
  }};
}}

function renderSeries() {{
  const idx = parseInt(selProduct.value || '0', 10);
  const s = D.series[idx];
  if (selModel.value === 'gru600' && !s.has_gru) syncModelOptions(s);
  const H = parseInt(selHorizon.value, 10);
  const xHist = D.dates84.slice(0, 56);
  const xFut = D.dates84.slice(56, 56 + H);
  const yAct = s.actual28.slice(0, H);
  const mKey = selModel.value || 'lgbm';
  const cKey = selCompare.value || 'snaive';
  const mInfo = modelByKey[mKey];
  const isLgbm = (mKey === 'lgbm');
  const showBand = isLgbm || chkRefBand.checked;

  document.getElementById('seriesTitle').innerHTML = `${{s.store}} / ${{s.item}} — ${{H}}-Day Untouched Holdout <span class="badge ${{s.has_gru ? 'badge-ok' : 'badge-muted'}}">${{s.has_gru ? 'GRU Subset ✓' : 'No GRU on this SKU'}}</span>`;
  document.getElementById('seriesMeta').textContent = `Category: ${{s.cat}} | Dept: ${{s.dept}} | Regime: ${{s.regime}} | Selected: ${{mInfo.label}} — ${{mInfo.note}}`;

  const traces = [
    {{ x: xHist.concat(xFut), y: s.hist56.concat(yAct), name:'Actual Sales', line:{{color:'#0f172a', width:1.8}}, mode:'lines+markers', marker:{{size:3}} }},
  ];
  if (showBand) {{
    const bandLabel = isLgbm ? 'LightGBM H28 P10–P90 Band' : 'LightGBM H28 P10–P90 Ref (NOT from ' + mInfo.label + ')';
    const bandFill = isLgbm ? 'rgba(15,118,110,0.16)' : 'rgba(217,119,6,0.12)';
    traces.push({{ x:xFut, y:s.lgbm_p90.slice(0,H), mode:'lines', line:{{width:0}}, showlegend:false, hoverinfo:'skip' }});
    traces.push({{ x:xFut, y:s.lgbm_p10.slice(0,H), mode:'lines', fill:'tonexty', fillcolor:bandFill, line:{{width:0}}, name:bandLabel }});
  }}
  traces.push({{ x:xFut, y:s[mKey].slice(0,H), name:mInfo.label, line:{{color:mInfo.color, width:2.4}} }});
  if (cKey !== 'none' && cKey !== mKey && s[cKey]) {{
    const cInfo = modelByKey[cKey];
    traces.push({{ x:xFut, y:s[cKey].slice(0,H), name:cInfo.label, line:{{color:cInfo.color, width:1.9, dash:'dash'}} }});
  }}
  Plotly.newPlot('chartSeries', traces, {{
    margin:{{t:16, r:20, b:36, l:48}},
    hovermode:'x unified',
    legend:{{orientation:'h', y:1.12}},
    yaxis:{{title:'Units Sold', rangemode:'tozero'}},
    shapes:[{{type:'line', x0:xFut[0], x1:xFut[0], y0:0, y1:1, yref:'paper', line:{{color:'#dc2626', dash:'dot', width:1.5}}}}],
  }}, {{responsive:true}});

  // Dynamic per-SKU model comparison table
  const baseKey = (cKey !== 'none' && s[cKey]) ? cKey : 'snaive';
  const baseM = skuMetrics(yAct, s[baseKey].slice(0, H));
  const rankBy = selRank.value;
  const rows = MODELS.filter(m => s[m.key] !== null).map(m => {{
    const met = skuMetrics(yAct, s[m.key].slice(0, H));
    const baseVal = baseM[rankBy];
    const myVal = met[rankBy];
    const impPct = (baseVal !== null && baseVal > 0 && myVal !== null) ? 100*(baseVal - myVal)/baseVal : null;
    return {{ m, met, impPct }};
  }});
  const validVals = rows.map(r => r.met[rankBy]).filter(v => v !== null);
  const bestVal = validVals.length ? Math.min(...validVals) : null;
  document.getElementById('skuNote').textContent = `Baseline for relative improvement: ${{modelByKey[baseKey].label}} (positive % = better than baseline). Highlighted row = best ${{rankBy.toUpperCase()}} on this SKU & horizon.`;
  document.getElementById('tblSkuComp').innerHTML =
    '<thead><tr><th>Model</th><th class="num">MAE ↓</th><th class="num">RMSE ↓</th><th class="num">WMAPE % ↓</th><th class="num">Bias</th><th class="num">Actual Sum</th><th class="num">Pred Sum</th><th class="num">Abs Err ↓</th><th class="num">vs Baseline</th></tr></thead><tbody>' +
    rows.map(({{m, met, impPct}}) => {{
      const isBest = (bestVal !== null && met[rankBy] !== null && Math.abs(met[rankBy] - bestVal) < 1e-9);
      return `<tr class="${{isBest ? 'best' : ''}}"><td>${{m.label}}</td><td class="num">${{met.mae.toFixed(3)}}</td><td class="num">${{met.rmse.toFixed(3)}}</td><td class="num">${{met.wmape !== null ? (met.wmape*100).toFixed(1)+'%' : 'N/A'}}</td><td class="num">${{met.bias.toFixed(3)}}</td><td class="num">${{met.act_sum.toFixed(0)}}</td><td class="num">${{met.pred_sum.toFixed(1)}}</td><td class="num">${{met.abs_err.toFixed(1)}}</td><td class="num">${{impPct !== null ? (impPct>=0?'+':'')+impPct.toFixed(1)+'%' : 'N/A'}}</td></tr>`;
    }}).join('') + '</tbody>';
}}

selStore.addEventListener('change', refreshProducts);
selCat.addEventListener('change', refreshProducts);
selRegime.addEventListener('change', refreshProducts);
selProduct.addEventListener('change', () => {{ syncModelOptions(D.series[parseInt(selProduct.value, 10)]); renderSeries(); }});
[selModel, selCompare, selHorizon, selRank, chkRefBand].forEach(el => el.addEventListener('change', renderSeries));
refreshProducts();

// 4 Separate Aligned Independent-Axis Charts for Matched 600-Series Holdout
const gC = D.holdout.matched_600series_gru_holdout;
const gKeys = Object.keys(gC);
const gLabels = gKeys.map(k => k.replace('_600','').replace('lgbm_direct_3bucket','LGBM 3B').replace('pytorch_gru','PyTorch GRU').replace('seasonal_naive_7','SNaive 7d').replace('tsb_intermittent','TSB'));
const gColors = ['#dc2626','#0f766e','#d97706','#7c3aed'];
function barPanel(id, title, yTitle, vals, fmt) {{
  Plotly.newPlot(id, [{{
    x:gLabels, y:vals, type:'bar', marker:{{color:gColors}},
    text:vals.map(fmt), textposition:'outside', hovertemplate:'%{{x}}: %{{y:.4f}}<extra></extra>',
  }}], {{
    title:{{text:title, font:{{size:13}}}},
    margin:{{t:38, b:38, l:50, r:12}},
    yaxis:{{title:yTitle, automargin:true}},
  }}, {{responsive:true}});
}}
barPanel('chartM_wmape', 'WMAPE (%) — ↓ lower is better', 'WMAPE %', gKeys.map(k => gC[k].wmape*100), v => v.toFixed(2)+'%');
barPanel('chartM_rmse', 'RMSE (units) — ↓ lower is better', 'Units', gKeys.map(k => gC[k].rmse), v => v.toFixed(3));
barPanel('chartM_mae', 'MAE (units) — ↓ lower is better', 'Units', gKeys.map(k => gC[k].mae), v => v.toFixed(3));
barPanel('chartM_bias', 'Relative Bias (%) — → 0% is best', '% Bias', gKeys.map(k => gC[k].pct_bias*100), v => v.toFixed(1)+'%');

// Full Leaderboard
document.getElementById('tblLeaderboard').innerHTML =
  '<thead><tr><th>Model</th><th class="num">WRMSSE ↓</th><th class="num">WMAPE % ↓</th><th class="num">RMSE ↓</th><th class="num">MAE ↓</th><th class="num">Rel. Bias %</th></tr></thead><tbody>' +
  hLB.map(r => `<tr class="${{r.model==='lgbm_store_direct_3bucket'?'best':''}}"><td>${{r.model}}</td><td class="num">${{r.wrmsse.toFixed(5)}}</td><td class="num">${{(r.wmape*100).toFixed(2)}}%</td><td class="num">${{r.rmse.toFixed(4)}}</td><td class="num">${{r.mae.toFixed(4)}}</td><td class="num">${{(r.pct_bias*100).toFixed(2)}}%</td></tr>`).join('') + '</tbody>';

// SHAP Top 15 (automargin + readable names + raw name in hover!)
const sh = [...D.shap15].reverse();
Plotly.newPlot('chartShap', [{{
  y: sh.map(x => x.label),
  x: sh.map(x => x.val),
  customdata: sh.map(x => x.raw),
  type:'bar', orientation:'h', marker:{{color:'#0f766e'}},
  hovertemplate: '<b>%{{y}}</b><br>Raw feature: <code>%{{customdata}}</code><br>Mean |SHAP|: %{{x:.5f}}<extra></extra>',
}}], {{
  margin:{{t:14, r:20, b:40, l:16}},
  yaxis:{{automargin:true, tickfont:{{size:11.5}}}},
  xaxis:{{title:'Mean |SHAP| Contribution (units)', automargin:true}},
}}, {{responsive:true}});

// Section B: Hurdle & Seasonal TSB
const hm = D.hurdle.model_comparison_fold4;
document.getElementById('hurdleMeta').textContent = `Stage 1 Brier: ${{D.hurdle.hurdle_stage1_brier_score}} | Log Loss: ${{D.hurdle.hurdle_stage1_log_loss}} | Stage 2 Pos. MAE: ${{D.hurdle.hurdle_stage2_positive_mae}} (bias ${{D.hurdle.hurdle_stage2_positive_bias}})`;
document.getElementById('tblHurdle').innerHTML =
  '<thead><tr><th>Model (3 States, F4)</th><th class="num">WMAPE % ↓</th><th class="num">RMSE ↓</th><th class="num">MAE ↓</th><th class="num">Rel. Bias %</th></tr></thead><tbody>' +
  Object.entries(hm).map(([k,v]) => `<tr class="${{k==='lgbm_direct_3bucket'?'best':''}}"><td>${{k}}</td><td class="num">${{(v.wmape*100).toFixed(2)}}%</td><td class="num">${{v.rmse.toFixed(4)}}</td><td class="num">${{v.mae.toFixed(4)}}</td><td class="num">${{(v.pct_bias*100).toFixed(2)}}%</td></tr>`).join('') + '</tbody>';
const cb = D.hurdle.hurdle_stage1_calibration_bins;
Plotly.newPlot('chartHurdleCal', [
  {{ x:cb.map(b=>b.mean_pred_prob), y:cb.map(b=>b.empirical_pos_rate), mode:'lines+markers', name:'Hurdle Stage 1', line:{{color:'#0f766e', width:2.2}} }},
  {{ x:[0,1], y:[0,1], mode:'lines', name:'Perfect Calibration', line:{{color:'#64748b', dash:'dash'}} }},
], {{ title:{{text:'Hurdle P(sales > 0) Reliability Curve', font:{{size:12}}}}, margin:{{t:32,b:36,l:46,r:16}}, xaxis:{{title:'Predicted Prob'}}, yaxis:{{title:'Empirical Rate'}}, legend:{{orientation:'h', y:1.18}} }}, {{responsive:true}});

// Section B: GRU 5-Variant Ablation
const gv = D.gru_ablation.variants;
const lgb600f4 = D.gru_ablation.lgbm_direct_3bucket_matched_600;
Plotly.newPlot('chartGruAbl', [
  {{ x:gv.map(v=>v.variant.replace('gru_','')).concat(['LGBM 3B']), y:gv.map(v=>v.fold4_metrics.pct_bias*100).concat([lgb600f4.pct_bias*100]), type:'bar', name:'Rel. Bias %', marker:{{color:'#dc2626'}} }},
], {{ title:{{text:'GRU Relative Bias (%) by Loss & Covariate Setup (→ 0% better)', font:{{size:12}}}}, margin:{{t:34,b:52,l:48,r:16}}, yaxis:{{title:'% Bias'}} }}, {{responsive:true}});
document.getElementById('tblGruAbl').innerHTML =
  '<thead><tr><th>Variant (600 SKUs, F4)</th><th class="num">WMAPE%</th><th class="num">RMSE</th><th class="num">Rel.Bias%</th><th class="num">Time</th></tr></thead><tbody>' +
  gv.map(v => `<tr><td>${{v.variant}}</td><td class="num">${{(v.fold4_metrics.wmape*100).toFixed(2)}}%</td><td class="num">${{v.fold4_metrics.rmse.toFixed(4)}}</td><td class="num">${{(v.fold4_metrics.pct_bias*100).toFixed(2)}}%</td><td class="num">${{v.duration_sec.toFixed(0)}}s</td></tr>`).join('') +
  `<tr class="best"><td>lgbm_direct_3bucket (ref)</td><td class="num">${{(lgb600f4.wmape*100).toFixed(2)}}%</td><td class="num">${{lgb600f4.rmse.toFixed(4)}}</td><td class="num">${{(lgb600f4.pct_bias*100).toFixed(2)}}%</td><td class="num">-</td></tr></tbody>`;

// Section B: Bias Calibration & Ensemble (Fold 3 -> Fold 4)
const bc = D.bias_cal.nested_calibration_and_ensemble_f3_to_f4;
const calKeys = ['uncalibrated_lgbm_h28','global_mult_calibrated','horizon_mult_calibrated','shrinkage_store_calibrated','slsqp_ensemble_nonneg','hurdle_only'];
document.getElementById('tblCalEns').innerHTML =
  '<thead><tr><th>Method (Fit F3 → Eval F4)</th><th class="num">WRMSSE-3 ↓</th><th class="num">WMAPE% ↓</th><th class="num">RMSE ↓</th><th class="num">Rel.Bias%</th></tr></thead><tbody>' +
  calKeys.map(k => {{
    const v = bc[k];
    return `<tr><td>${{k}}</td><td class="num">${{v.wrmsse_3stores.toFixed(5)}}</td><td class="num">${{(v.wmape*100).toFixed(2)}}%</td><td class="num">${{v.rmse.toFixed(4)}}</td><td class="num">${{(v.pct_bias*100).toFixed(2)}}%</td></tr>`;
  }}).join('') + '</tbody>';
const dowD = D.bias_cal.fold4_full_bias_diagnostics.by_day_of_week;
const dowK = Object.keys(dowD);
Plotly.newPlot('chartBiasDow', [{{
  x:dowK, y:dowK.map(k=>dowD[k].pct_bias*100), type:'bar', marker:{{color:'#2563eb'}},
}}], {{ title:{{text:'LightGBM Fold 4 Relative Bias (%) by Day of Week (30,490 SKUs)', font:{{size:12}}}}, margin:{{t:34,b:40,l:48,r:16}}, yaxis:{{title:'% Bias'}} }}, {{responsive:true}});

// Section B: Probabilistic Calibration
const qc = D.qcal;
const qRows = [
  ['Before Repair (Fold 4)', qc.before_repair_p10_p90],
  ['After Monotonic Repair', qc.after_repair_p10_p90],
  ['Actual Zero Days (y=0)', qc.zero_vs_nonzero_actual.actual_zero_days],
  ['Actual Positive Days (y>0)', qc.zero_vs_nonzero_actual.actual_positive_days],
  ['CQR Before (3 states)', qc.nested_cqr_fold3_to_fold4_3stores.before_cqr_fold4],
  ['CQR After (q̂='+qc.nested_cqr_fold3_to_fold4_3stores.q_hat_80_offset+')', qc.nested_cqr_fold3_to_fold4_3stores.after_cqr_fold4],
];
document.getElementById('tblQCal').innerHTML =
  '<thead><tr><th>Slice</th><th class="num">Cov%</th><th class="num">Below</th><th class="num">Above</th><th class="num">Width</th><th class="num">Winkler ↓</th></tr></thead><tbody>' +
  qRows.map(([n,v]) => `<tr><td>${{n}}</td><td class="num">${{(v.coverage*100).toFixed(1)}}%</td><td class="num">${{(v.below_lower_rate*100).toFixed(1)}}%</td><td class="num">${{(v.above_upper_rate*100).toFixed(1)}}%</td><td class="num">${{v.mean_width.toFixed(2)}}</td><td class="num">${{v.winkler_score_a20.toFixed(3)}}</td></tr>`).join('') + '</tbody>';
const qrKeys = Object.keys(qc.by_regime);
Plotly.newPlot('chartQCal', [
  {{ x:qrKeys, y:qrKeys.map(k=>qc.by_regime[k].coverage*100), name:'Empirical Cov %', type:'bar', marker:{{color:'#0f766e'}} }},
  {{ x:qrKeys, y:qrKeys.map(k=>qc.by_regime[k].above_upper_rate*100), name:'Above P90 %', type:'bar', marker:{{color:'#dc2626'}} }},
  {{ x:qrKeys, y:qrKeys.map(k=>qc.by_regime[k].below_lower_rate*100), name:'Below P10 %', type:'bar', marker:{{color:'#2563eb'}} }},
], {{ title:{{text:'P10–P90 Coverage & Tail Miss Rates by Regime (Fold 4)', font:{{size:12}}}}, barmode:'group', margin:{{t:34,b:36,l:46,r:16}}, legend:{{orientation:'h', y:1.18}} }}, {{responsive:true}});

// Section B: Business-Level Cumulative Matrix
const lw = D.business.levels_x_windows;
const busRows = [];
for (const [lvl, wins] of Object.entries(lw)) {{
  for (const [wName, mods] of Object.entries(wins)) {{
    busRows.push(`<tr><td>${{lvl}}</td><td>${{wName}}</td><td class="num">${{(mods.lgbm_direct_3bucket.wmape*100).toFixed(2)}}%</td><td class="num">${{(mods.seasonal_naive_7.wmape*100).toFixed(2)}}%</td><td class="num">${{(mods.tsb_intermittent.wmape*100).toFixed(2)}}%</td><td class="num">${{(mods.moving_average_28.wmape*100).toFixed(2)}}%</td><td class="num">${{(mods.lgbm_direct_3bucket.pct_bias*100).toFixed(2)}}%</td></tr>`);
  }}
}}
document.getElementById('tblBusiness').innerHTML =
  '<thead><tr><th>Hierarchy Level</th><th>Window</th><th class="num">LGBM WMAPE%</th><th class="num">SNaive7 WMAPE%</th><th class="num">TSB WMAPE%</th><th class="num">MA28 WMAPE%</th><th class="num">LGBM Bias%</th></tr></thead><tbody>' +
  busRows.join('') + '</tbody>';
</script>
</body>
</html>"""
    out_path = cfg.root / "artifacts" / "eval" / "m5_checkpoint2b_dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
