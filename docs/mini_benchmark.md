# M5 mini benchmark · v1.1.0 candidate

The bundled historical M5 research is unchanged. This separate experiment uses the application forecasting functions on 108 series × 504 days (54,432 observed sales). Run `python scripts/mini_benchmark.py` from the project root on Windows with the app and local-boost extras and the original M5 sales_train_evaluation.csv in data/raw/m5. Raw fold results are in [mini_results.csv](mini_results.csv).

From d_1438 through d_1941, take 12 items per store (CA_1, TX_1, WI_1) per demand stratum, seeded 11. Strata use only the first 364 days' nonzero rates (≤25%, ≤75%, >75%). All recorded zeros count as demand observations, so stockouts and prelaunch zeros can distort results. No future prices, promotions or realized sales enter features. Store/category codes and calendar weekdays are known at forecast time.

Use expanding histories, first calibrating after day 364. Rank by equal-weight mean daily WMAPE across horizons and selection origins 392, 420 and 448. Reserve origin 476 for final evaluation. Forecast 28 days once and score nested prefixes. Both Tweedie models use identical direct features, weekly training origins from day 28 with complete 28-day labels before cutoff, 80 trees, two threads and seed 11. Weekly sampling limits runtime and differs from full app training. Baselines use their native history rules.

**Choose seasonal TSB** for this mix by selection WMAPE. It ties plain TSB on selection cost. XGBoost leads final mean WMAPE, narrowly ahead of LightGBM, but both underpredict. Seasonal naive wins final mean cost. A single holdout cannot establish a durable lead.

| Model | Selection WMAPE | Final 7d | 14d | 28d | Final mean | Mean cost |
|---|---:|---:|---:|---:|---:|---:|
| seasonal_tsb_7 | 63.92% | 60.64% | 61.10% | 63.46% | 61.73% | 5226.0 |
| tsb_intermittent | 65.82% | 62.05% | 61.87% | 64.85% | 62.92% | 5226.0 |
| lgbm_tweedie | 67.91% | 58.42% | 59.57% | 62.15% | 60.05% | 5395.6 |
| xgb_tweedie | 68.15% | 58.40% | 59.06% | 61.27% | 59.58% | 5280.2 |
| moving_average_28 | 68.46% | 64.49% | 64.05% | 67.10% | 65.21% | 5797.5 |
| seasonal_naive_7 | 76.27% | 72.41% | 71.09% | 72.18% | 71.89% | 4968.7 |
| croston_sba | 78.31% | 65.91% | 62.69% | 64.85% | 64.48% | 5329.3 |
| last_value_naive | 90.63% | 70.15% | 73.07% | 76.35% | 73.19% | 6550.7 |

## Final window

WMAPE is total absolute error / total sales. MAE and RMSE use daily units. Bias is total signed error / total sales. Nominal 90% bands use prior folds' 90th percentile absolute errors pooled over series by lead, separate from app P10–P90 diagnostics. Simulate one order per series equal to cumulative forecast, no initial stock, fractional quantities, unit excess cost 1 and shortage cost 5. These are cost units for a single cycle, separate from the full inventory simulator.

| Days | Model | MAE | RMSE | Bias | Coverage | Cost |
|---:|---|---:|---:|---:|---:|---:|
| 7 | xgb_tweedie | 1.506 | 3.125 | -14.47% | 89.95% | 2452.5 |
| 7 | lgbm_tweedie | 1.507 | 3.161 | -14.19% | 89.42% | 2449.5 |
| 7 | seasonal_tsb_7 | 1.564 | 3.119 | -11.00% | 87.83% | 2413.1 |
| 7 | tsb_intermittent | 1.600 | 3.268 | -11.00% | 88.23% | 2413.1 |
| 7 | moving_average_28 | 1.663 | 3.442 | -13.10% | 88.76% | 2651.5 |
| 7 | croston_sba | 1.700 | 3.480 | -12.03% | 89.55% | 2626.5 |
| 7 | last_value_naive | 1.810 | 3.593 | 12.00% | 90.74% | 2622.0 |
| 7 | seasonal_naive_7 | 1.868 | 3.621 | -10.15% | 87.17% | 2322.0 |
| 14 | xgb_tweedie | 1.532 | 3.241 | -14.63% | 89.35% | 4653.4 |
| 14 | lgbm_tweedie | 1.545 | 3.313 | -14.99% | 89.15% | 4742.0 |
| 14 | seasonal_tsb_7 | 1.585 | 3.250 | -11.50% | 87.83% | 4453.0 |
| 14 | tsb_intermittent | 1.605 | 3.336 | -11.50% | 88.16% | 4453.0 |
| 14 | croston_sba | 1.626 | 3.447 | -12.52% | 89.48% | 4594.2 |
| 14 | moving_average_28 | 1.661 | 3.513 | -13.59% | 88.29% | 4945.0 |
| 14 | seasonal_naive_7 | 1.844 | 3.580 | -10.66% | 88.69% | 4280.0 |
| 14 | last_value_naive | 1.896 | 3.836 | 11.37% | 90.67% | 5702.0 |
| 28 | xgb_tweedie | 1.566 | 3.167 | -13.12% | 88.92% | 8734.7 |
| 28 | lgbm_tweedie | 1.588 | 3.303 | -14.15% | 88.76% | 8995.2 |
| 28 | seasonal_tsb_7 | 1.622 | 3.254 | -10.17% | 87.67% | 8811.8 |
| 28 | tsb_intermittent | 1.657 | 3.349 | -10.17% | 87.80% | 8811.8 |
| 28 | croston_sba | 1.657 | 3.410 | -11.21% | 89.09% | 8767.4 |
| 28 | moving_average_28 | 1.715 | 3.547 | -12.29% | 87.73% | 9796.0 |
| 28 | seasonal_naive_7 | 1.845 | 3.527 | -9.32% | 89.05% | 8304.0 |
| 28 | last_value_naive | 1.951 | 3.945 | 13.04% | 90.61% | 11328.0 |

## Resource measurements

Final fit includes feature generation. Inference covers 108 × 28 predictions including feature construction. Baseline state computation is included in inference. File size measures serialized booster only. Peak working set is the isolated Windows worker high-water mark across all five origins including Python and libraries. Single-run timings vary. LightGBM 4.7.0 and XGBoost 3.5.0.

| Model | Fit s | Inference ms | Peak MiB | Booster bytes |
|---|---:|---:|---:|---:|
| last_value_naive | 0.0000 | 0.017 | 140.3 | — |
| seasonal_naive_7 | 0.0000 | 0.015 | 140.3 | — |
| moving_average_28 | 0.0000 | 0.030 | 140.4 | — |
| croston_sba | 0.0000 | 6.677 | 141.3 | — |
| tsb_intermittent | 0.0000 | 7.059 | 141.2 | — |
| seasonal_tsb_7 | 0.0000 | 8.268 | 141.4 | — |
| xgb_tweedie | 0.5946 | 10.120 | 403.7 | 171735 |
| lgbm_tweedie | 0.3736 | 3.964 | 441.2 | 144175 |
