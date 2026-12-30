"""Centralized environment-driven settings for the OptiDemand FastAPI backend."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def resolve_app_root() -> Path:
    """Resolve application root reliably for both editable repo installs and non-editable wheels.

    Priority:
      1. Explicit `OPTIDEMAND_APP_ROOT` environment variable.
      2. Source repository root (only when `alembic.ini` exists there — true for editable installs).
      3. Current working directory (when `alembic.ini` exists there — e.g. `/app` in containers).
      4. Fallback to source ancestor for path validation errors to surface clearly.
    """
    env_root = os.environ.get("OPTIDEMAND_APP_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    repo_candidate = Path(__file__).resolve().parents[3]
    if (repo_candidate / "alembic.ini").is_file() and (repo_candidate / "alembic").is_dir():
        return repo_candidate
    cwd = Path.cwd().resolve()
    if (cwd / "alembic.ini").is_file() and (cwd / "alembic").is_dir():
        return cwd
    return repo_candidate


_REPO_ROOT = resolve_app_root()


class APISettings(BaseSettings):
    """Typed configuration loaded from environment variables (`OPTIDEMAND_*`)."""

    model_config = SettingsConfigDict(
        env_prefix="OPTIDEMAND_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "OptiDemand API"
    app_version: str = "1.1.0"
    environment: str = "development"  # development | staging | production | test
    debug: bool = False

    # Persistence: local SQLite WAL default; switch to PostgreSQL with postgresql+psycopg://...
    database_url: str = Field(
        default=f"sqlite:///{(_REPO_ROOT / 'data' / 'api' / 'optidemand.db').as_posix()}"
    )
    auto_migrate: bool = True

    # Physically separate storage for uploaded datasets, custom models, checkpoints, job logs
    storage_dir: Path = Field(default=_REPO_ROOT / "data" / "api" / "storage")
    # Application root & Alembic migration assets (explicit, never tied blindly to site-packages)
    app_root: Path = Field(default_factory=resolve_app_root)
    alembic_ini: Path | None = Field(default=None)
    alembic_dir: Path | None = Field(default=None)

    # Read-only reference to existing official M5 benchmarks (never written by custom routes)
    m5_benchmarks_dir: Path = Field(default=_REPO_ROOT / "artifacts" / "benchmarks")
    bundled_benchmarks_dir: Path = Field(default=_REPO_ROOT / "benchmarks" / "m5_summary")
    m5_manifests_dir: Path = Field(default=_REPO_ROOT / "artifacts" / "manifests")
    samples_dir: Path = Field(default=_REPO_ROOT / "samples")
    local_datasets_dir: Path = Field(default=_REPO_ROOT / "data" / "external_test")
    container_mode: bool = False
    allow_arbitrary_local_paths: bool | None = None
    import_dir_hint: str | None = None

    # Upload & compute limits
    max_upload_bytes: int = Field(default=0, ge=0)
    max_csv_rows: int = Field(default=0, ge=0)
    max_columns: int = Field(default=64, ge=4)
    max_request_body_bytes: int = Field(default=0, ge=0)

    # Background job controls
    enable_dispatcher: bool = True
    max_concurrent_jobs: int = Field(default=1, ge=1, le=8)
    job_poll_interval_sec: float = Field(default=0.25, ge=0.05, le=10.0)
    job_lease_sec: int = Field(default=120, ge=10, le=3600)
    job_heartbeat_sec: float = Field(default=2.0, ge=0.5, le=60.0)
    job_cancel_grace_sec: float = Field(default=5.0, ge=0.5, le=60.0)
    job_os_headroom_gb: float = Field(default=1.0, ge=0.1, le=32.0)
    job_default_worker_rss_gb: float = Field(default=0.75, ge=0.1, le=16.0)
    job_min_free_disk_gb: float = Field(default=1.0, ge=0.05, le=100.0)
    job_max_wait_sec: float = Field(default=30.0, ge=0.0, le=3600.0)
    job_sse_poll_sec: float = Field(default=0.35, ge=0.05, le=5.0)
    job_sse_heartbeat_sec: float = Field(default=15.0, ge=1.0, le=60.0)
    job_sse_max_duration_sec: float = Field(default=300.0, ge=5.0, le=3600.0)

    # Security (secrets strictly from env vars; never hardcoded)
    api_key: str | None = None
    # Optional JSON mapping {"secret_key_a": "owner_a", "secret_key_b": "owner_b"}
    api_keys_json: str | None = None
    allow_unauthenticated_local: bool = True
    allow_owner_header_in_dev: bool = True
    # Only set true in loopback-bound dev Compose where Docker NAT presents host 127.0.0.1 as RFC1918 bridge IP.
    allow_private_proxy_in_dev: bool = False
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8768", "http://localhost:8768", "http://127.0.0.1:5173"]
    )
    cors_allow_credentials: bool = False

    # Log level
    log_level: str = "INFO"

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors(cls, v: object) -> list[str]:
        if isinstance(v, str):
            raw = v.strip()
            if not raw:
                return []
            if raw.startswith("["):
                return list(json.loads(raw))
            return [item.strip() for item in raw.split(",") if item.strip()]
        return list(v)  # type: ignore[arg-type]

    def parsed_api_key_map(self) -> dict[str, str]:
        """Return mapping of secret API key -> authoritative owner_id."""
        mapping: dict[str, str] = {}
        if self.api_keys_json:
            data = json.loads(self.api_keys_json)
            if not isinstance(data, dict):
                raise ValueError("OPTIDEMAND_API_KEYS_JSON must be a JSON object mapping key -> owner_id.")
            for k, owner in data.items():
                if not isinstance(k, str) or not isinstance(owner, str) or not k or not owner:
                    raise ValueError("Invalid entry in OPTIDEMAND_API_KEYS_JSON.")
                mapping[k] = owner
        if self.api_key:
            mapping.setdefault(self.api_key, "default")
        return mapping

    @property
    def is_local_dev_env(self) -> bool:
        return self.environment.lower() in ("development", "test")

    @property
    def can_register_arbitrary_paths(self) -> bool:
        if self.allow_arbitrary_local_paths is not None:
            return self.allow_arbitrary_local_paths
        return self.is_local_dev_env and not self.container_mode

    def model_post_init(self, __context: object) -> None:
        # Keep public deployment limits separate from the local workspace.
        if not self.is_local_dev_env:
            self.max_upload_bytes = self.max_upload_bytes or 50 * 1024**2
            self.max_request_body_bytes = self.max_request_body_bytes or 55 * 1024**2
            self.max_csv_rows = self.max_csv_rows or 500_000

    def validate_security_posture(self) -> None:
        """Fail closed outside development/test when credentials are missing (Review 016 B1)."""
        key_map = self.parsed_api_key_map()
        if not self.is_local_dev_env:
            if not key_map:
                raise RuntimeError(
                    f"OPTIDEMAND_API_KEYS_JSON or OPTIDEMAND_API_KEY must be configured when environment='{self.environment}'."
                )
            if self.allow_unauthenticated_local:
                raise RuntimeError(
                    f"OPTIDEMAND_ALLOW_UNAUTHENTICATED_LOCAL must be false when environment='{self.environment}'."
                )
            if self.allow_owner_header_in_dev:
                raise RuntimeError(
                    f"OPTIDEMAND_ALLOW_OWNER_HEADER_IN_DEV must be false when environment='{self.environment}'."
                )
            if self.allow_private_proxy_in_dev:
                raise RuntimeError(
                    f"OPTIDEMAND_ALLOW_PRIVATE_PROXY_IN_DEV must be false when environment='{self.environment}'."
                )

    @property
    def auth_required(self) -> bool:
        return bool(self.api_key or self.api_keys_json) or not (self.allow_unauthenticated_local and self.is_local_dev_env)

    @property
    def alembic_ini_path(self) -> Path:
        return (self.alembic_ini or (self.app_root / "alembic.ini")).resolve()

    @property
    def alembic_script_dir(self) -> Path:
        return (self.alembic_dir or (self.app_root / "alembic")).resolve()

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    def ensure_directories(self) -> None:
        if self.is_sqlite:
            from sqlalchemy.engine import make_url

            db_file = make_url(self.database_url).database
            if db_file and db_file != ":memory:":
                Path(db_file).parent.mkdir(parents=True, exist_ok=True)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        if not self.local_datasets_dir.exists():
            try:
                self.local_datasets_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                # Read-only mounted import directory in container mode; skip creation silently.
                pass


def get_settings() -> APISettings:
    return APISettings()
