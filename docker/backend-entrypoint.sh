#!/bin/sh
set -eu

# Verify mounted volume directories exist and are writable by non-root user (UID 10001).
for dir in /app/data/db /app/data/storage; do
  if [ ! -d "$dir" ]; then
    mkdir -p "$dir" || {
      echo "ERROR: Cannot create required directory '$dir'." >&2
      exit 1
    }
  fi
  if [ ! -w "$dir" ]; then
    echo "ERROR: Directory '$dir' is not writable by UID $(id -u). Adjust host/volume ownership to 10001:10001." >&2
    exit 1
  fi
done

# Run Alembic schema migrations deliberately BEFORE starting Uvicorn (serialized via flock).
python -m optidemand.api.migrate

# Single Uvicorn worker is MANDATORY while JobDispatcher runs in-process inside FastAPI lifespan.
# Increasing --workers would duplicate background job dispatchers and race SQLite writes.
export OPTIDEMAND_AUTO_MIGRATE=false
exec uvicorn optidemand.api.main:app \
  --host 0.0.0.0 \
  --port "${OPTIDEMAND_PORT:-8000}" \
  --workers 1 \
  --timeout-graceful-shutdown 15 \
  --proxy-headers \
  --forwarded-allow-ips="${OPTIDEMAND_FORWARDED_ALLOW_IPS:-127.0.0.1}"
