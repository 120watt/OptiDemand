"""SQLAlchemy engine/session factory, SQLite WAL pragmas, lock retry, and Alembic runner."""

from __future__ import annotations

import time
from collections.abc import Callable, Generator
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

_REPO_ROOT = Path(__file__).resolve().parents[4]


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy 2.0 engine configured for SQLite WAL or PostgreSQL pooling."""
    if database_url.startswith("sqlite"):
        eng = create_engine(
            database_url,
            connect_args={"check_same_thread": False, "timeout": 15.0},
            future=True,
        )

        @event.listens_for(eng, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _conn_record) -> None:
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA busy_timeout=15000")
            if ":memory:" not in database_url:
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")
            cur.close()

        return eng

    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        future=True,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)


def run_alembic_migrations(engine: Engine, target: str = "head") -> None:
    """Run Alembic migrations programmatically against an existing SQLAlchemy engine."""
    alembic_ini = _REPO_ROOT / "alembic.ini"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("script_location", str(_REPO_ROOT / "alembic").replace("%", "%%"))
    cfg.set_main_option("sqlalchemy.url", engine.url.render_as_string(hide_password=False).replace("%", "%%"))
    with engine.begin() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, target)


def run_with_sqlite_retry[T](
    fn: Callable[[], T],
    *,
    session: Session | None = None,
    max_retries: int = 5,
    base_sleep_sec: float = 0.05,
) -> T:
    """Retry short write transactions briefly on transient SQLite lock contention, rolling back first."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except OperationalError as exc:
            if session is not None:
                try:
                    session.rollback()
                except Exception:
                    pass
            msg = str(exc).lower()
            if ("locked" in msg or "busy" in msg) and attempt < max_retries:
                time.sleep(base_sleep_sec * (2**attempt))
                continue
            raise
    raise RuntimeError("Unreachable retry loop exit.")


def check_db_ready(engine: Engine) -> bool:
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return True


def session_scope(factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    session = factory()
    try:
        yield session
    finally:
        session.close()
