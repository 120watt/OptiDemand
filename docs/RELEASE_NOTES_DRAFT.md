# OptiDemand v0.1.0-rc2 — Draft Release Notes (Not Published)

> **Draft only — local release candidate 2 prepared for independent review. No GitHub push, remote branch, version tag, or public release has been performed.**

## What Changed Since RC1 (`d7665c2` → RC2)
- **Immutable Artifacts & Feature/SHAP Parity (Codex A, `cfc1a35`):**
  - Per-experiment immutable `models/{experiment_id}/` artifact directories with staged training + single DB commit, coherent `ArtifactIdentity` across `/models`, `/series`, `/forecasts`, `/explain`, and `/calibration`, and `manifest_sha256` binding companion arrays (`409 artifact_integrity_error` on tampering).
  - Shared single feature builder across training, inference, and `explain_custom_lgbm` (verified `24/24` TreeSHAP parity combinations: max margin error `1.7764e-15`, max `exp()` vs `float32` error `4.3828e-05`).
  - Strict string-read identifiers (`"001"` vs `"1"`), strict `YYYY-MM-DD`/`YYYYMMDD` date parsing, per-step training support (`422 horizon_not_trained`), validation-bounded intervals, `512 MiB` expanded-matrix guard, and canonical `resolve_sku_idx()` ordering.
- **Inventory Timing, Path-Indexed CRN, MILP Oracle & Export Gating (Codex B, `03ae1a4`):**
  - EOD review timing `t+1..t+1+P`, missing evaluation cells rejected with `422 incomplete_evaluation_panel`, per-path donor sampling for short histories, and exact `P`-day horizon requests.
  - New **`POST /api/v1/datasets/{dataset_id}/inventory/monte-carlo/compare`** endpoint using path-indexed CRN (`crn_scheme="path_indexed_v1"`, `delta_direction="stress_minus_baseline"`), paired `MC SE` & 95% CI, marginal P95 Δ, zero-demand valid pairs, and effective `L + delta >= 0` validation.
  - Unrounded internal shortage metrics, structured `CalculationSteps` (`signed_target_adjustment`, `selected_target_source`), MILP max-demand endpoint for 100% fill, `Decimal` `ROUND_CEILING` minimum required budget, exact tie vs near-tie classification, backend `AllocationRow.allocation_status`, and fail-closed `_optimization_export` covering BOTH standalone AND `full_workflow` nested results.
- **Windows Handle-Verified Lifecycle & Alembic Hygiene (Gemini Helium XH, `d730535`, `1e15557`):**
  - Replaced raw-PID handling with stdlib-only `scripts/optidemand_lifecycle.py` using Win32 `OpenProcess`/`GetProcessTimes` FILETIME + exe + cmdline/host/port/root ownership verification, lockfile exclusion, `/api/v1/ready` + HTML signature checks, and transactional startup rollback.
  - Fixed `alembic/env.py` `%` escaping for Windows URL-encoded paths and `.env` loading.
- **`RC2-C34` Corrected M5 Timing Recomputation (Gemini Helium XH, `2a8596d`):**
  - Frozen Phase 6 scripts (`run_phase6_experiments.py`, `run_phase6d_attribution.py`, `run_phase6d_full30k_112d.py`) indexed `weekly[t // 7]` instead of `(t + 1) // 7` (**7 days early**, zero future-target leakage). Preserved all frozen `phase6*` artifacts untouched.
  - Separately versioned corrected rerun (`artifacts/benchmarks/rc2_c34_full30k_112d.json` & `rc2_c34_attribution.json`, `assert_conservation=True`, `29.3s`, peak RSS `1,072.62 MB`) yielded lower costs & higher fill across all 5 policies at full `30,490 × 112d` scale: SN7 `(R,S)` `$854,902.55` (`-10.90%`), SN7 `(R,s,S)+EOQ` `$457,680.69` (`-8.37%`), STSB7 `(R,s,S)+EOQ` `$477,866.82` (`-7.05%`), LGBM `(R,S)` `$1,048,976.60` (`-6.23%`), LGBM `(R,s,S)+EOQ` `$484,673.72` (`-5.37%`; `+$26,993.02` / `+5.90%` vs SN7, 95% CI `[+$13,587.69, +$35,607.35]`). Corrected 3-store Shapley headline reduction: **`-41.80%`** (`φ(Policy+EOQ) = -$147,815.84` [`79.26%`], `φ(Forecast) = +$37,090.37`, `φ(Safety Stock) = +$1,589.48`).
- **Frontend Integration & UX Hardening (Gemini Helium XH, `95b735a`, `185a9a0`, RC2 integration commit):**
  - Preserved URL deep-links (`useUrlSkuContext`), `SavedScenarios` schema `v2`, `localStorage` quota safety, `model_artifact_id` interval pinning, optional dashed `Extended tail` toggle, server-side paired CRN Baseline vs Stress panel in Risk Analysis, `signed_target_adjustment` + target basis in Inventory Planner, backend `allocation_status` in Budget Optimizer, and mobile accordions.
- **CI Artifact Isolation (`RC2-C31`):**
  - Registered `@pytest.mark.requires_m5_artifacts` in `pyproject.toml` and tagged M5-dependent tests so `.github/workflows/ci.yml` executes cleanly from a Git-only checkout with zero Kaggle/M5 files.

## Known Limitations
- Pre-RC2 custom model artifacts trained before `cfc1a35` lack `manifest_sha256` and require retraining after upgrading.
- Simulated inventory assumptions only (no confirmed stockouts, wholesale costs, or supplier lead times in M5 or custom uploads).
- Custom `lgbm_tweedie` currently uses 11 lag/rolling/intermittency/calendar/group features (promo/holiday/price/region are stored and explored but not fed into custom LightGBM).
- GRU evaluated on 600-series CPU subset only; no LSTM implemented.
- `SavedScenarios` persists in browser `localStorage` only.
- Post-reset independent Codex (`gpt-6.3-astra`, `high`) review of Gemini-authored RC2 changes is pending Codex quota reset.
