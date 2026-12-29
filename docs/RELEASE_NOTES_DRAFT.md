# OptiDemand v1.0.0 — Draft Release Notes (Not Published)

> **Draft only — no Git remote, push, package publish, image publish, deployment, or release tag has been performed.**

## Highlights
- **End-to-End Forecasting & Inventory Optimization Platform:**
  - Strict separation between read-only **Official M5 Research Benchmarks** (`59,181,090` raw rows, `30,490` series, `3,414,880` SKU-days, RC2-C34 timing-corrected primary results) and **Custom Dataset Planning** (CSV/Parquet uploads ≤ `50 MB` / `500k` rows, live `/imports` discovery, honest gap-vs-zero semantics).
  - Chronological baselines (Seasonal Naive 7d, Moving Average 28d, Croston/SBA, TSB) and LightGBM Tweedie `p=1.2` with direct-horizon calibrated `P10–P90` bands and native gain + TreeSHAP contributions.
  - Exact protection-period `P = R + max(L − 1, 0)` order planner, lost-sales/backorder backtests, path-indexed CRN Monte Carlo risk analysis, and HiGHS MILP budget optimization with fail-closed `HTTP 409` exports.
- **Verified Production Containerization (Phase 11D, Live Docker Desktop `4.102.0` / Engine `29.10.1`):**
  - Multi-stage non-root backend (`optidemand-api`, Python `3.12.16`, UID `10001`, `1.32 GB`, `41` packages, zero research/ML bloat, `tini`, `libgomp1`, serialized Alembic migrations, `--workers 1`, `~170–189 MiB` runtime RAM).
  - Multi-stage static frontend (`optidemand-web`, Node `22` `vite build 728ms` → `nginxinc/nginx-unprivileged:1.27-alpine`, UID `101`, `76.8 MB`, `~19 MiB` runtime RAM, SSE-safe unbuffered `/api/` proxy, `55m` upload cap).
  - Fixed loopback-bound dev Compose Docker-bridge NAT (`172.19.0.1`) via opt-in `OPTIDEMAND_ALLOW_PRIVATE_PROXY_IN_DEV=true` (strictly forbidden outside dev/test; `false` in `compose.prod.yaml`).
  - Live-verified: dev smoke + `stop`/`start` + `force-recreate` + deterministic post-recreation forecast + Project A/B `404` isolation, connected browser E2E (`0` console/page/HTTP errors), and production Compose auth/SSE/export/restart persistence.
- **CI/CD Pipelines (`.github/workflows/ci.yml`, `.github/workflows/release.yml`):**
  - 5-job CI (`backend`, `frontend`, `integration`, `container`, `security`) and 7-job gated GHCR release workflow (shared publish lock, lowercase owner normalization, non-root & Alembic assertions, `IMAGE_IDENTITIES.json` checksum check, tag revalidation immediately before `latest`, dry-run default). *Configured locally — not yet executed on GitHub.*
- **Licensing & Support:** Canonical root [MIT LICENSE](../LICENSE) (`Copyright (c) 2026 Devansh Srivastava`), aligned across `pyproject.toml`, `frontend/package.json`, and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Support: `devsrivastava54@gmail.com`.

## Verified M5 Benchmark Headline (RC2-C34 Timing-Corrected)
- **Locked Holdout (`30,490` series × `28d`):** LightGBM WRMSSE `0.64816` (WMAPE `71.82%`, RMSE `2.12201`, Rel. Bias `-5.80%`) vs Seasonal Naive 7d `0.86970` (`86.22%`, `2.67689`, `-7.36%`).
- **Full-Scale 10-Store Simulation (`3,414,880` SKU-days, `112d`):** SN7 `(R,s,S)+EOQ` `$457,680.69` vs LGBM `(R,s,S)+EOQ` `$484,673.72` (`+$26,993.02` unrounded / `+5.90%`, 95% CI `[+$13,587.69, +$35,607.35]`).
- **3-Store Shapley (`9,147` SKUs):** `−41.80%` (`−$109,135.99`), driven by Policy+EOQ (`−$147,815.84`, `79.26%`), Forecast (`+$37,090.37`, `19.89%`), and Safety Stock (`+$1,589.48`, `0.85%`).
- All inventory figures are **simulated outcomes under explicit assumptions**, not observed commercial P&L.

## Known Limitations & Open Advisories
- **`lightgbm==4.7.0` (`CVE-2026-92786` / `GHSA-fhjh-xqqj-cjf5`, CVSS 4.0 `8.5 HIGH`):** No patched PyPI release available yet. Mitigated by server-only SHA-256-verified `.lgb.txt` storage (no user model uploads). Mandatory `pip-audit` CI gates remain blocking until patched or granted an owner-approved expiring exception.
- Single-user loopback/local trust posture by default (not public multi-tenant SaaS without external TLS, OIDC/per-tenant auth, PostgreSQL, backups, and rate limiting).
- Pre-RC2 custom model artifacts require retraining; `SavedScenarios` persists in browser `localStorage`.
