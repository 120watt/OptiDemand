# Metrics, Economic Formulas & Methodological Limitations

## Forecasting Metrics
| Metric | Formula | Direction | Notes |
|---|---|---|---|
| **MAE** | `mean(|y - yhat|)` | Lower is better | Units |
| **RMSE** | `sqrt(mean((y - yhat)^2))` | Lower is better | Units; penalizes large errors |
| **WMAPE** | `sum(|y - yhat|) / sum(|y|)` | Lower is better | Returned as ratio by backend (`0.71817` = `71.82%`); `null` when `sum(|y|) == 0` |
| **Bias** | `mean(yhat - y)` | Closer to 0 | Positive = overforecast, negative = underforecast |
| **WRMSSE** | Weighted RMSSE across 12 M5 hierarchy levels | Lower is better | Official M5 metric (`0.64816` champion vs `0.86970` SN7) |
| **P10–P90 Coverage** | `mean(lo <= y <= hi)` | Target `80%` | Empirical diagnostic on in-sample validation residuals for custom uploads |
| **Winkler 80 Score** | `(hi - lo) + (2/0.2) * max(lo - y, 0) + (2/0.2) * max(y - hi, 0)` | Lower is better | Rewards narrow, well-calibrated intervals |
| **Pinball Loss (q)** | `mean(max(q*(y - p), (q - 1)*(y - p)))` | Lower is better | Proper scoring rule for quantile `q` |

## Inventory & Optimization Formulas
- **Protection period (`EOD-order / SOD-receipt`):** `P = R + max(L - 1, 0)`. (Example: `L=7, R=7 → P=13`.)
- **Retail-to-wholesale proxy:** `unit_cost = retail_price * (1 - assumed_gross_margin)` (default margin `30%`).
- **Daily holding cost:** `holding_per_day = unit_cost * (annual_holding_rate / 365)`.
- **Lost-sale penalty:** `lost_sale_penalty = (retail_price - unit_cost) * lost_margin_multiplier + extra_goodwill_penalty`.
- **Total relevant cost (daily simulation):** `holding_cost + ordering_cost + stockout_or_backorder_cost (+ terminal backlog liability when enabled)`. *COGS of fulfilled sales is deliberately excluded from `total_relevant_cost` because adding COGS + lost margin without revenue rewards stockouts.*
- **MILP objective (protection-period proxy):** Minimizes discrete expected relevant cost over protection period `P` using terminal expected surplus/shortage proxies — distinct from multi-cycle daily simulated cost.
- **Fill rate:** `fulfilled_immediate / total_eval_demand` (`null` if zero demand).
- **Cycle service level (CSL):** fraction of complete review cycles (`cycle_days == R`) with zero stockout units.
- **HiGHS MILP:** Discrete Multiple-Choice Knapsack selecting exactly 1 candidate quantity per SKU to minimize expected relevant cost proxy subject to procurement budget, optional total/per-SKU capacity, optional `min_fill_rate_pct` (`0–100%`), MOQ, and case-pack multiples.

## Honest Limitations & Non-Claims
1. **No confirmed stockouts or on-hand history:** Neither M5 nor custom CSV uploads contain historical on-hand stock, supplier lead times, wholesale costs, or confirmed lost-demand labels. All inventory outcomes are **simulated** under documented assumptions.
2. **Policy vs forecast attribution (RC2-C34 Primary):** Under `$2.00/SKU-line` ordering fee, the timing-corrected **RC2-C34** reductions — **`−41.80%`** 3-store Shapley cube (`φ(Policy+EOQ) = −$147,815.84` [`79.26%`], `φ(Forecast) = +$37,090.37` [`19.89%`], `φ(Safety Stock) = +$1,589.48` [`0.85%`]) and **`−43.31%`** 10-store cross-policy (`$854,902.55 → $484,673.72`) — are **primarily driven by `(R,s,S)` + EOQ batching**, not isolated LightGBM forecast superiority over Seasonal Naive 7 (matched 10-store LGBM costs **`+$26,993.02` / `+5.90%`**, 95% 7-day MBB CI `[+$13,587.69, +$35,607.35]`). *(Superseded frozen Phase 6 values: `−46.62%` full 10-store, `−44.52%` matched 3-store, `−47.15%` initial Phase 6A.)*
3. **Phase 6 M5 forecast timing correction (`RC2-C34`):** Preserved Phase 6 M5 scripts (`run_phase6_experiments.py`, `run_phase6d_attribution.py`, `run_phase6d_full30k_112d.py`) indexed `weekly[t // 7, :, :P]` at review offset 6 (`d_1808`), consuming `d_1802..d_1814` rather than `d_1809..d_1821` (**7 days early** — timing defect, not future leakage). All frozen reports are preserved unaltered as superseded historical evidence. The separately versioned corrected recomputation (`scripts/run_rc2_c34_corrected_m5.py --run` → `rc2_c34_full30k_112d.json` & `rc2_c34_attribution.json`, exact `(t+1)//7` EOD slicing, `assert_conservation=True`) is **primary** across API/UI/README: SN7 `(R,S)` `$854,902.55` (`-10.90%`), SN7 `(R,s,S)+EOQ` `$457,680.69` (`-8.37%`), STSB7 `(R,s,S)+EOQ` `$477,866.82` (`-7.05%`), LGBM `(R,S)` `$1,048,976.60` (`-6.23%`), LGBM `(R,s,S)+EOQ` `$484,673.72` (`-5.37%`).
4. **Custom LightGBM feature scope:** Custom uploaded `lgbm_tweedie` currently consumes 11 causal lag/rolling/intermittency/calendar/group features (`lag_1`, `lag_7`, `lag_14`, `rmean_7`, `rmean_28`, `rstd_28`, `zero_prop_28`, `dow`, `is_weekend`, `horizon_step`, `group_code`). `promo`, `holiday`, `price`, and `region` are preserved in Parquet/EDA/feature tables but do not currently enter custom LightGBM training.
5. **GRU research scope:** PyTorch GRU was evaluated strictly on a stratified **600-series CPU subset**, NOT on all 30,490 M5 SKUs. No LSTM model is implemented.
6. **Custom prediction intervals & residual proxy:** In-sample empirical residual quantiles from the chronological validation window are diagnostic only, not out-of-sample conformal guarantees. Custom uncertainty draws derive from deviations around a fitted historical-mean proxy rather than full rolling-origin OOF error histories. Extrapolated tail days never receive calibrated interval bands.
7. **Non-causal explainability:** Native LightGBM gain importance and `pred_contrib=True` TreeSHAP values reflect associative splits, not causal price/promo elasticity.
