"""Alembic migration environment — dialect-portable (SQLite local default & PostgreSQL)."""

from __future__ import annotations

import os
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool
from sqlalchemy.engine import make_url

from optidemand.api.db import models as _models  # noqa: F401 — register metadata
from optidemand.api.db.base import Base
from optidemand.api.settings import APISettings

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

_DEFAULT_URL = "sqlite:///data/api/optidemand.db"
configured_url = config.get_main_option("sqlalchemy.url")
env_url = os.environ.get("OPTIDEMAND_DATABASE_URL")
if config.attributes.get("connection") is not None:
    effective_url = str(config.attributes["connection"].engine.url)
elif env_url:
    effective_url = env_url
    config.set_main_option("sqlalchemy.url", effective_url.replace("%", "%%"))
elif configured_url and configured_url != _DEFAULT_URL:
    effective_url = configured_url
else:
    effective_url = APISettings().database_url
    config.set_main_option("sqlalchemy.url", effective_url.replace("%", "%%"))

if config.attributes.get("connection") is None and effective_url.startswith("sqlite"):
    db_file = make_url(effective_url).database
    if db_file and db_file != ":memory:":
        Path(db_file).parent.mkdir(parents=True, exist_ok=True)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=url.startswith("sqlite"),
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = config.attributes.get("connection")
    if connectable is not None:
        url = str(connectable.engine.url)
        context.configure(
            connection=connectable,
            target_metadata=target_metadata,
            render_as_batch=url.startswith("sqlite"),
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()
        return

    engine = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    url = str(engine.url)
    with engine.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=url.startswith("sqlite"),
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
