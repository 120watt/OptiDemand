# Third-Party Notices & License Attribution

## OptiDemand Application License
- OptiDemand's original source code is licensed under the **MIT License** — see the root [LICENSE](../LICENSE) file (`Copyright (c) 2026 Devansh Srivastava`).
- `pyproject.toml` (`license = { text = "MIT" }`) and `frontend/package.json` (`"license": "MIT"`) match the root `LICENSE`.
- This MIT license applies **solely** to OptiDemand's original code and documentation; it does **not** relicense third-party dependencies, container base images, or external datasets.

## Key Open-Source Runtime & Build Dependencies
The following open-source packages are used (not redistributed inside source control — installed via `pip` / `npm` under their respective upstream licenses):

| Component | Purpose | Upstream License |
|---|---|---|
| FastAPI / Starlette | REST API framework | MIT / BSD-3-Clause |
| Uvicorn | ASGI server | BSD-3-Clause |
| Pydantic / pydantic-settings | Request/config validation | MIT |
| SQLAlchemy / Alembic | ORM & schema migrations | MIT |
| DuckDB | Analytical SQL engine | MIT |
| Apache Arrow / PyArrow | Columnar storage & Parquet | Apache-2.0 |
| Polars | Fast DataFrame ingestion | MIT |
| NumPy / SciPy (HiGHS) / Pandas | Numerical computing & MILP | BSD-3-Clause / MIT |
| XGBoost (`xgboost-cpu`, prod `.[app]`) | Gradient boosted forecasting & TreeSHAP | Apache-2.0 |
| psutil / PyYAML / python-multipart | Resource checks, config, uploads | BSD-3-Clause / MIT / Apache-2.0 |
| React / React Router / TanStack Query & Table | Frontend UI & state | MIT |
| Apache ECharts | Interactive data visualization | Apache-2.0 |
| Radix UI / Lucide Icons / Tailwind CSS / Inter font | UI primitives, icons, styling | MIT / ISC / OFL-1.1 |
| Nginx (`nginx-unprivileged`) | Container static server & proxy | BSD-2-Clause |
| `tini` / `libgomp1` | Container PID 1 init / OpenMP | MIT / GPL-3.0 GCC Runtime Library Exception |

### Optional Research / Development Packages (Not in Minimal `.[app]` Prod Image)
- LightGBM (MIT — optional `.[ml]` for reproducing historical M5 benchmarks; excluded from `.[app]` container image due to unpatched `CVE-2026-92786`), Plotly (MIT), Matplotlib (PSF-based), PyTorch (BSD-3-Clause), scikit-learn (BSD-3-Clause), statsmodels (BSD-3-Clause), Optuna (MIT), SHAP (MIT), pytest (MIT), Ruff (MIT), Vitest (MIT), ESLint (MIT), TypeScript (Apache-2.0).

### Dataset Attribution
- **Official M5 Forecasting Dataset:** © Walmart / University of Nicosia (Makridakis Open Forecasting Center). **Raw data, SKU identifiers, and row-level predictions are NOT redistributed in this repository.** Tracked files in `benchmarks/m5_summary/` contain compact aggregate portfolio-level evaluation metrics only.
