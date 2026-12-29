# OptiDemand v1.1.0 candidate

- Enable LightGBM and XGBoost alongside six statistical models in the Windows launcher. Standard images retain the XGBoost dependency policy.
- Bind TreeSHAP to a trained booster artifact, show elapsed training and validation time and model file size, and recommend by validation WMAPE within a run.
- Add a [rolling-origin benchmark](mini_benchmark.md) with three selection folds and a separate final window.
- Refresh container runtimes and add persistent Windows start and stop commands. Read the [security disclosure](SECURITY_AND_DEPLOYMENT.md) before using local LightGBM.

# OptiDemand v1.0.0 — Release Notes

## Highlights
- **End-to-End Forecasting & Inventory Optimization Platform:**
  - Strict separation between read-only **Official M5 Research Benchmarks** (`59,181,090` raw rows, `30,490` series, `3,414,880` SKU-days, RC2-C34 timing-corrected primary results) and **Custom Dataset Planning** (CSV/Parquet uploads ≤ `50 MB` / `500k` rows, live `/imports` discovery, honest gap-vs-zero semantics).
  - Chronological baselines (Seasonal Naive 7d, Moving Average 28d, Croston/SBA, TSB, Seasonal TSB 7d) and **`XGBoost Tweedie p=1.2`** (`xgboost-cpu==3.5.0`) with direct-horizon calibrated `P10–P90` bands, native `.xgb.json` persistence, gain importance, and exact TreeSHAP (`pred_contribs=True`) explanations.
  - Exact protection-period `P = R + max(L − 1, 0)` order planner, lost-sales/backorder backtests, path-indexed CRN Monte Carlo risk analysis, and HiGHS MILP budget optimization with fail-closed `HTTP 409` actionable exports.
- **Security Remediation (`CVE-2026-92786` / `GHSA-fhjh-xqqj-cjf5` & `GHSA-wp8c-jm64-5g84`):**
  - Authoritative checks confirmed LightGBM `<= 4.7.0` has **no patched release** (`v4.7.0` latest on PyPI/GitHub; PR `#7366` unmerged with `CHANGES_REQUESTED`; PR `#7587` unmerged).
  - Migrated the hardened production `.[app]` runtime and Docker image from `lightgbm` to **`xgboost-cpu==3.5.0`** (`6.3 MB` Linux wheel, zero CUDA, **`0` vulnerabilities in `pip-audit`** without any suppression or `--ignore-vuln`).
  - Retained `lightgbm` strictly in the optional `.[ml]` extra (lazy-imported) so offline M5 research benchmarks remain reproducible and accurately attributed to `LightGBM` (`lgbm_store_direct_3bucket`).
  - Added `overrides: { "parse5": "^8.1.1" }` in `frontend/package.json` so both `npm audit --omit=dev` and full `npm audit` report **`0` vulnerabilities**.
- **Hardened Multi-Stage Containers & Node 24 CI/CD:**
  - `optidemand-api`: `python:3.12-slim-bookworm`, non-root UID `10001`, `1.33 GB`, `38` runtime packages, zero `lightgbm`/PyTorch/Plotly/dev bloat, `tini`, `libgomp1`, serialized Alembic migrations, `--workers 1`.
  - `optidemand-web`: Node `22` `vite build` → `nginxinc/nginx-unprivileged:1.30-alpine3.24-slim` (UID `101`, **`32.32 MB`**, down from `76.80 MB`; `docker scout` critical/high dropped from `18C/69H` to `6C/14H` base OS findings with `0` app JS vulns).
  - Upgraded all GitHub Actions in `.github/workflows/ci.yml` and `release.yml` to native Node 24 majors (`actions/checkout@v7`, `actions/setup-python@v7`, `actions/setup-node@v7`, `actions/upload-artifact@v7`, `actions/download-artifact@v8`, `docker/login-action@v4`).
  - Verified live container smoke tests (`container_smoke_test.py --check-restart`, deterministic post-recreation forecast, XGBoost native TreeSHAP, HiGHS CSV reconciliation).
- **Licensing & Support:** MIT License (`Copyright (c) 2026 Devansh Srivastava`). Support: `devsrivastava54@gmail.com`.

## Verified M5 Benchmark Headline (RC2-C34 Timing-Corrected, Preserved Research Runs)
- **Locked Holdout (`30,490` series × `28d`):** LightGBM `lgbm_store_direct_3bucket` WRMSSE `0.64816` (WMAPE `71.82%`, RMSE `2.12201`, Rel. Bias `-5.80%`) vs Seasonal Naive 7d `0.86970` (`86.22%`, `2.67689`, `-7.36%`).
- **Full-Scale 10-Store Simulation (`3,414,880` SKU-days, `112d`):** SN7 `(R,s,S)+EOQ` `$457,680.69` vs LGBM `(R,s,S)+EOQ` `$484,673.72` (`+$26,993.02` unrounded / `+5.90%`, 95% CI `[+$13,587.69, +$35,607.35]`).
- **3-Store Shapley (`9,147` SKUs):** `−41.80%` (`−$109,135.99`), driven by Policy+EOQ (`−$147,815.84`, `79.26%`), Forecast (`+$37,090.37`, `19.89%`), and Safety Stock (`+$1,589.48`, `0.85%`).
- All inventory figures are **simulated outcomes under explicit assumptions**, not observed commercial P&L.

## Operational Scope & Residual Base-Image Notes
- Single-user loopback/local trust posture by default (not public multi-tenant SaaS without external TLS, OIDC/per-tenant auth, PostgreSQL, backups, and rate limiting).
- Base-image `docker scout cves` reports upstream OS/base packages (`python:3.12-slim-bookworm` Debian Bookworm `perl` + base-image `setuptools 70.3.0` outside `/opt/venv`; Alpine `3.24` `musl`/`busybox` in `nginx-unprivileged:1.30-alpine3.24-slim`), while both `pip-audit` and `npm audit` report **`0` application dependency vulnerabilities**.
- Target container images (published only after all CI and container gates pass): `ghcr.io/120watt/optidemand-api:1.0.0` and `ghcr.io/120watt/optidemand-web:1.0.0` (plus `latest` and `sha-<short>`).
