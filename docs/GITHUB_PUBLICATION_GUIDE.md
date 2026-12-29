# GitHub Publication & Release Guide (Owner Action Required)

> **Status:** Prepared locally only — **no remote operations, pushes, repository creation, tags, or GHCR publishes have been executed.**

## Important Pre-Check Finding (`2026-12-30`)
Read-only `gh repo view 120watt/OptiDemand` confirmed that **`https://github.com/120watt/OptiDemand` ALREADY EXISTS as a PUBLIC, non-empty, unarchived repository** (last pushed `2026-12-27T21:15:15Z`, referencing the older prototype description with LSTM).

**Do NOT blindly force-push over it.** Choose one option before Step 1:
- **Option A (Recommended — Preserve history & start Private cleanly):** Rename the existing GitHub repository to `120watt/OptiDemand-legacy` (and optionally archive it), then create a fresh **Private** `120watt/OptiDemand` for this rebuilt codebase.
- **Option B (New repository name):** Create a fresh **Private** `120watt/OptiDemand-v2` without touching the existing public repository.

---

## Proposed Repository Metadata
- **Owner / Repo:** `120watt/OptiDemand` (initially **Private**)
- **Description:** `End-to-end retail demand forecasting, probabilistic uncertainty, inventory simulation, CRN Monte Carlo risk analysis, and HiGHS MILP budget optimization platform (FastAPI, React/TypeScript, DuckDB, LightGBM, Docker).`
- **Topics:** `demand-forecasting`, `inventory-optimization`, `lightgbm`, `time-series`, `operations-research`, `milp`, `highs`, `monte-carlo`, `fastapi`, `react`, `typescript`, `echarts`, `duckdb`, `docker`, `m5-forecasting`
- **Release Title:** `OptiDemand v1.0.0 — Reproducible Forecasting & Inventory Optimization Platform`
- **Release Notes:** See [RELEASE_NOTES_DRAFT.md](RELEASE_NOTES_DRAFT.md).

---

## 11-Step Owner-Approved Publication Procedure
1. **Create an empty Private repository** under `120watt` (after resolving the existing-repo choice above):
   ```powershell
   gh repo create 120watt/OptiDemand --private --description "End-to-end retail demand forecasting, probabilistic uncertainty, inventory simulation, CRN Monte Carlo risk analysis, and HiGHS MILP budget optimization platform."
   ```
2. **Configure `origin` safely** (verify no existing remote first):
   ```powershell
   git remote -v
   git remote add origin https://github.com/120watt/OptiDemand.git
   ```
3. **Push `main`:**
   ```powershell
   git push -u origin main
   ```
4. **Observe GitHub Actions (`ci.yml`):** Expect `backend`, `frontend`, `integration`, and `container` to pass. **Expect `security` (`pip-audit`) to fail** on `lightgbm==4.7.0` (`CVE-2026-92786`, no PyPI fix yet).
5. **Resolve the `security` gate explicitly** (never silently disable `pip-audit`):
   - Upgrade `lightgbm` immediately if a patched release has appeared on PyPI, **OR**
   - Approve a narrowly scoped, expiring exception (draft template below) in `.github/workflows/ci.yml` and `.github/workflows/release.yml` referencing the review date and expiration.
6. **Execute `release.yml` in dry-run mode (`publish=false`)** via GitHub Actions → *OptiDemand Container Release (GHCR)* → *Run workflow* (`tag=v1.0.0`, `publish=false`). Confirm all 6 verification jobs pass without pushing images.
7. **Review package publication readiness:** Confirm `IMAGE_IDENTITIES.json`, non-root UID checks, prod auth check, and `compose.prod.yaml` tags (`ghcr.io/120watt/optidemand-{api,web}`).
8. **Obtain final owner sign-off before changing visibility:** Confirm root `LICENSE` (MIT), `HelpPage.tsx` email (`devsrivastava54@gmail.com`), and `CVE-2026-92786` disclosure before switching `Private → Public` in GitHub Settings.
9. **Create the versioned tag & release:**
   ```powershell
   git tag -a v1.0.0 -m "OptiDemand v1.0.0"
   git push origin v1.0.0
   ```
10. **Verify published GHCR container images:** Confirm `ghcr.io/120watt/optidemand-api:1.0.0`, `optidemand-web:1.0.0`, `sha-<short>`, `1.0`, and `latest` exist, then test pulling & starting `compose.prod.yaml` on a clean host/project.
11. **Rollback procedure:** Back up DB and storage volumes before upgrading; pin `OPTIDEMAND_IMAGE_TAG` to the prior verified semver or immutable `sha-<short>` tag and run `docker compose -f compose.prod.yaml up -d` (restore matching pre-upgrade DB backup if schema changed).

---

## Optional Time-Bounded Exception Template (NOT Activated)
Only apply with explicit owner approval if LightGBM still lacks a patched release when publishing:
```yaml
# Owner-approved expiring exception for CVE-2026-92786 (lightgbm==4.7.0, no upstream fix as of 2026-12-30).
# Compensating control: server-only isolated model storage, SHA-256 manifest verification, zero user model uploads.
# Review & expire by: 2027-01-30 (remove immediately once lightgbm > 4.7.0 ships a fix).
pip-audit --progress-spinner off --ignore-vuln CVE-2026-92786
```
