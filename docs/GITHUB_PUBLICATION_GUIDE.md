# GitHub Publication & Release Runbook

Repository: **`https://github.com/120watt/OptiDemand`** (public, default branch `main`).

The rewritten OptiDemand platform replaces the original prototype inside this repository while preserving both commit histories via an unrelated-histories `-s ours` merge. None of the obsolete prototype files remain on `main`.

## Remaining Steps Before a Versioned GHCR Release
1. **Monitor CI (`.github/workflows/ci.yml`):**
   - Expected passing jobs: `backend`, `frontend`, `integration`, `container`.
   - Expected blocking failure until patched: `security` (`pip-audit`) flags `lightgbm==4.7.0` (`CVE-2026-92786`, no PyPI fix yet).
2. **Resolve the Python security gate explicitly** (never silently disable `pip-audit`):
   - Upgrade `lightgbm` immediately when a patched release ships on PyPI, **or**
   - Approve a narrowly scoped, expiring exception referencing the review date and server-only SHA-256-verified model storage:
     ```yaml
     # Owner-approved expiring exception for CVE-2026-92786 (lightgbm==4.7.0).
     # Compensating control: server-only isolated model storage, SHA-256 manifest verification, no user model uploads.
     # Review & expire by: 2027-01-30 (remove once lightgbm > 4.7.0 ships a fix).
     pip-audit --progress-spinner off --ignore-vuln CVE-2026-92786
     ```
3. **Dry-run `.github/workflows/release.yml` (`publish=false`):** Trigger manually via GitHub Actions (`tag=v1.0.0`, `publish=false`) and confirm verification jobs pass without pushing images.
4. **Publish a versioned release (only after security gate resolution and owner approval):**
   ```powershell
   git tag -a v1.0.0 -m "OptiDemand v1.0.0"
   git push origin v1.0.0
   ```
5. **Verify published GHCR images & rollback readiness:** Confirm `ghcr.io/120watt/optidemand-api:1.0.0`, `optidemand-web:1.0.0`, `sha-<short>`, `1.0`, and `latest` exist and test `compose.prod.yaml` on a clean host. For rollback, back up DB/storage volumes first, pin `OPTIDEMAND_IMAGE_TAG` to a prior verified semver or `sha-<short>` tag, and run `docker compose -f compose.prod.yaml up -d`.
