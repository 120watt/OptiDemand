"""Standalone database migration entrypoint for container startup (`python -m optidemand.api.migrate`)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from optidemand.api.db.session import (
    create_db_engine,
    resolve_alembic_paths,
    run_alembic_migrations,
)
from optidemand.api.settings import get_settings

logger = logging.getLogger("optidemand.api.migrate")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = get_settings()
    cfg.validate_security_posture()
    cfg.ensure_directories()

    ini_path, script_dir = resolve_alembic_paths(cfg.alembic_ini_path, cfg.alembic_script_dir)
    logger.info(
        "Resolved migration assets: app_root=%s ini=%s script_dir=%s",
        cfg.app_root,
        ini_path,
        script_dir,
    )

    lock_path = Path(cfg.storage_dir) / ".migrate.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        # Serialize concurrent startups inside Linux containers; safe no-op on Windows.
        try:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except Exception:
            pass
        engine = create_db_engine(cfg.database_url)
        try:
            logger.info("Running Alembic migrations to head (dialect=%s)...", engine.dialect.name)
            run_alembic_migrations(
                engine,
                "head",
                alembic_ini=ini_path,
                script_location=script_dir,
            )
            logger.info("Migrations completed successfully.")
        except Exception:
            logger.exception("Database migration failed.")
            raise
        finally:
            engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(main())
