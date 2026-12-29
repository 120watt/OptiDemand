# Third-Party Notices & License Confirmation Checklist

## Project License Status (Confirmation Required Before Public Release)
- `pyproject.toml` declares `license = { text = "MIT" }` for `optidemand` (`Devansh Srivastava`).
- No root `LICENSE` file has been added yet. **Action required:** Confirm MIT (or select another license) and add the signed root `LICENSE` file before making the repository public.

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
| LightGBM | Gradient boosted forecasting | MIT |
| psutil / PyYAML / python-multipart | Resource checks, config, uploads | BSD-3-Clause / MIT / Apache-2.0 |
| React / React Router / TanStack Query & Table | Frontend UI & state | MIT |
| Apache ECharts | Interactive data visualization | Apache-2.0 |
| Radix UI / Lucide Icons / Tailwind CSS / Inter font | UI primitives, icons, styling | MIT / ISC / OFL-1.1 |
| Nginx (`nginx-unprivileged`) | Container static server & proxy | BSD-2-Clause |
| `tini` / `libgomp1` | Container PID 1 init / OpenMP | MIT / GPL-3.0 GCC Runtime Library Exception |

### Optional Research / Development Packages (Not in Minimal `.[app]` Prod Image)
- Plotly (MIT), Matplotlib (PSF-based), PyTorch (BSD-3-Clause), scikit-learn (BSD-3-Clause), XGBoost (Apache-2.0), statsmodels (BSD-3-Clause), Optuna (MIT), SHAP (MIT), pytest (MIT), Ruff (MIT), Vitest (MIT), ESLint (MIT), TypeScript (Apache-2.0).

### Dataset Attribution
- **Official M5 Forecasting Dataset:** © Walmart / University of Nicosia (Makridakis Open Forecasting Center). **Raw data, SKU identifiers, and row-level predictions are NOT redistributed in this repository.** Tracked files in `benchmarks/m5_summary/` contain compact aggregate portfolio-level evaluation metrics only.
