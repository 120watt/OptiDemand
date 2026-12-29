# syntax=docker/dockerfile:1.7

# ---------------------------------------------------------------------------
# Stage 1: Build minimal production Python virtualenv (NO PyTorch/Jupyter/tests)
# ---------------------------------------------------------------------------
FROM python:3.12-slim-trixie AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy package metadata + source needed for clean non-editable install
COPY pyproject.toml README.md ./
COPY src/ ./src/

# Install ONLY minimal application runtime dependencies (`duckdb`, `pyarrow`, `polars`,
# `numpy`, `pandas`, `scipy`, `psutil`, `pyyaml` + `xgboost-cpu`, `fastapi`, `uvicorn[standard]`,
# `pydantic`, `pydantic-settings`, `python-multipart`, `sqlalchemy`, `alembic`).
# Explicitly excludes `research` (plotly/matplotlib), `ml` (lightgbm/statsmodels/optuna/shap),
# `dl` (torch), and `dev` (pytest/httpx/ruff).
ARG FORECAST_EXTRA=app
RUN pip install --upgrade pip \
 && pip install ".[${FORECAST_EXTRA}]" \
 && pip check \
 && pip uninstall -y pip

# ---------------------------------------------------------------------------
# Stage 2: Minimal non-root runtime image
# ---------------------------------------------------------------------------
FROM python:3.12-slim-trixie AS runtime

# libgomp1 is required by XGBoost OpenMP; tini provides PID 1 signal forwarding & clean shutdown.
RUN apt-get update \
 && apt-get -y upgrade \
 && apt-get install -y --no-install-recommends libgomp1 tini \
 && rm -rf /var/lib/apt/lists/* \
 && python -m pip uninstall -y setuptools pip \
 && groupadd --system --gid 10001 optidemand \
 && useradd --system --uid 10001 --gid optidemand --home /app --shell /usr/sbin/nologin optidemand

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPTIDEMAND_ENVIRONMENT=development \
    OPTIDEMAND_DATABASE_URL=sqlite:////app/data/db/optidemand.db \
    OPTIDEMAND_STORAGE_DIR=/app/data/storage \
    OPTIDEMAND_LOCAL_DATASETS_DIR=/imports \
    OPTIDEMAND_CONTAINER_MODE=true \
    OPTIDEMAND_ALLOW_ARBITRARY_LOCAL_PATHS=false \
    OPTIDEMAND_IMPORT_DIR_HINT=/imports \
    OPTIDEMAND_SAMPLES_DIR=/app/samples \
    OPTIDEMAND_BUNDLED_BENCHMARKS_DIR=/app/benchmarks/m5_summary \
    OPTIDEMAND_M5_BENCHMARKS_DIR=/app/artifacts/benchmarks \
    OPTIDEMAND_M5_MANIFESTS_DIR=/app/artifacts/manifests \
    OPTIDEMAND_APP_ROOT=/app \
    OPTIDEMAND_ALEMBIC_INI=/app/alembic.ini \
    OPTIDEMAND_ALEMBIC_DIR=/app/alembic

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=optidemand:optidemand alembic.ini ./
COPY --chown=optidemand:optidemand alembic/ ./alembic/
COPY --chown=optidemand:optidemand src/ ./src/
COPY --chown=optidemand:optidemand samples/ ./samples/
COPY --chown=optidemand:optidemand benchmarks/m5_summary/ ./benchmarks/m5_summary/
COPY --chown=optidemand:optidemand docker/backend-entrypoint.sh /app/entrypoint.sh

# Pre-create writable mount targets owned by non-root user + read-only /imports placeholder
RUN chmod 755 /app/entrypoint.sh \
 && mkdir -p /app/data/db /app/data/storage /imports /app/artifacts/benchmarks /app/artifacts/manifests \
 && chown -R optidemand:optidemand /app/data /app/artifacts

USER optidemand

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=4 \
  CMD python -c "import json, sys, urllib.request; d=json.loads(urllib.request.urlopen('http://127.0.0.1:8000/api/v1/ready', timeout=4).read().decode()); sys.exit(0 if d.get('status') == 'ready' else 1)"

ENTRYPOINT ["/usr/bin/tini", "--", "/app/entrypoint.sh"]
