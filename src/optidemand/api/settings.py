"""Centralized environment-driven settings for the OptiDemand FastAPI backend."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[3]


class APISettings(BaseSettings):
    """Typed configuration loaded from environment variables (`OPTIDEMAND_*`)."""

    model_config = SettingsConfigDict(
        env_prefix="OPTIDEMAND_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "OptiDemand API"
    app_version: str = "1.0.0"
    environment: str = "development"  # development | staging | production | test
    debug: bool = False

    # Persistence: local SQLite WAL default; switch to PostgreSQL with postgresql+psycopg://...
    database_url: str = Field(
        default=f"sqlite:///{(_REPO_ROOT / 'data' / 'api' / 'optidemand.db').as_posix()}"
    )
    auto_migrate: bool = True

    # Physically separate storage for uploaded datasets, custom models, checkpoints, job logs
    storage_dir: Path = Field(default=_REPO_ROOT / "data" / "api" / "storage")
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
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, ge=1024)
    max_csv_rows: int = Field(default=500_000, ge=100)
    max_columns: int = Field(default=64, ge=4)
    max_request_body_bytes: int = Field(default=55 * 1024 * 1024, ge=1024)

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

    @property
    def auth_required(self) -> bool:
        return bool(self.api_key or self.api_keys_json) or not (self.allow_unauthenticated_local and self.is_local_dev_env)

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
