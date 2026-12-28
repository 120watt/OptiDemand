"""Dialect-portable SQLAlchemy 2.0 ORM models matching Alembic 0001_initial_schema."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from optidemand.api.db.base import Base, utc_now

JOB_STATUSES: tuple[str, ...] = (
    "queued",
    "waiting_resources",
    "running",
    "paused",
    "completed",
    "failed",
    "cancelled",
)
TERMINAL_JOB_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})


class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (
        UniqueConstraint("owner_id", "id", name="uq_datasets_owner_id"),
        CheckConstraint("current_version >= 1", name="ck_datasets_version_pos"),
        Index("ix_datasets_owner_created", "owner_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    current_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["owner_id", "dataset_id"],
            ["datasets.owner_id", "datasets.id"],
            name="fk_ds_versions_owner_dataset",
            ondelete="CASCADE",
        ),
        UniqueConstraint("dataset_id", "version", name="uq_ds_versions_ds_ver"),
        UniqueConstraint("owner_id", "dataset_id", "version", name="uq_ds_versions_owner_ds_ver"),
        CheckConstraint("version >= 1", name="ck_ds_versions_pos"),
        CheckConstraint("row_count >= 0", name="ck_ds_versions_rows_nn"),
        Index("ix_ds_versions_dataset_id", "dataset_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(String(64), nullable=False)
    owner_id: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    fingerprint_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_format: Mapped[str] = mapped_column(String(16), nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    unique_series_count: Mapped[int] = mapped_column(Integer, nullable=False)
    date_min: Mapped[str | None] = mapped_column(String(32), nullable=True)
    date_max: Mapped[str | None] = mapped_column(String(32), nullable=True)
    column_mapping_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    validation_report_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    parquet_relpath: Mapped[str] = mapped_column(String(512), nullable=False)
    parquet_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class Experiment(Base):
    __tablename__ = "experiments"
    __table_args__ = (
        ForeignKeyConstraint(
            ["owner_id", "dataset_id"],
            ["datasets.owner_id", "datasets.id"],
            name="fk_experiments_owner_dataset",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["owner_id", "dataset_id", "dataset_version"],
            ["dataset_versions.owner_id", "dataset_versions.dataset_id", "dataset_versions.version"],
            name="fk_experiments_owner_ds_version",
            ondelete="CASCADE",
        ),
        UniqueConstraint("owner_id", "id", name="uq_experiments_owner_id"),
        Index("ix_experiments_owner_ds", "owner_id", "dataset_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_version: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(String(64), nullable=False)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    git_commit: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class ModelArtifact(Base):
    __tablename__ = "model_artifacts"
    __table_args__ = (
        ForeignKeyConstraint(
            ["owner_id", "experiment_id"],
            ["experiments.owner_id", "experiments.id"],
            name="fk_models_owner_experiment",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["owner_id", "dataset_id", "dataset_version"],
            ["dataset_versions.owner_id", "dataset_versions.dataset_id", "dataset_versions.version"],
            name="fk_models_owner_ds_version",
            ondelete="CASCADE",
        ),
        CheckConstraint("train_rows >= 0", name="ck_models_train_rows_nn"),
        Index("ix_models_owner_ds", "owner_id", "dataset_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), nullable=False)
    experiment_id: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_version: Mapped[int] = mapped_column(Integer, nullable=False)
    model_name: Mapped[str] = mapped_column(String(96), nullable=False)
    artifact_format: Mapped[str] = mapped_column(String(32), nullable=False)
    artifact_relpath: Mapped[str] = mapped_column(String(512), nullable=False)
    artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    feature_cols_json: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    train_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["owner_id", "dataset_id", "dataset_version"],
            ["dataset_versions.owner_id", "dataset_versions.dataset_id", "dataset_versions.version"],
            name="fk_jobs_owner_ds_version",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["owner_id", "experiment_id"],
            ["experiments.owner_id", "experiments.id"],
            name="fk_jobs_owner_experiment",
            ondelete="CASCADE",
        ),
        UniqueConstraint("owner_id", "idempotency_key", name="uq_jobs_owner_idem"),
        CheckConstraint(
            "status IN ('queued','waiting_resources','running','paused','completed','failed','cancelled')",
            name="ck_jobs_status_valid",
        ),
        CheckConstraint("progress_pct >= 0 AND progress_pct <= 100", name="ck_jobs_prog_bounds"),
        CheckConstraint("attempt_count >= 0", name="ck_jobs_attempts_nn"),
        CheckConstraint("max_attempts >= 1", name="ck_jobs_max_attempts_pos"),
        Index("ix_jobs_status_created", "status", "created_at"),
        Index("ix_jobs_owner_created", "owner_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    dataset_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    experiment_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    request_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    stage: Mapped[str] = mapped_column(String(64), nullable=False, default="queued")
    progress_pct: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    elapsed_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    eta_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    checkpoint_relpath: Mapped[str | None] = mapped_column(String(512), nullable=True)
    checkpoint_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    checkpoint_schema_version: Mapped[str | None] = mapped_column(String(16), nullable=True)
    log_relpath: Mapped[str | None] = mapped_column(String(512), nullable=True)
    telemetry_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    pause_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    worker_pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    worker_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)


class JobEvent(Base):
    __tablename__ = "job_events"
    __table_args__ = (
        ForeignKeyConstraint(["job_id"], ["jobs.id"], name="fk_job_events_job", ondelete="CASCADE"),
        UniqueConstraint("job_id", "seq", name="uq_job_events_job_seq"),
        Index("ix_job_events_job_id", "job_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(String(64), nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    stage: Mapped[str] = mapped_column(String(64), nullable=False)
    progress_pct: Mapped[float] = mapped_column(Float, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    telemetry_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class ResultRecord(Base):
    __tablename__ = "results"
    __table_args__ = (
        ForeignKeyConstraint(
            ["owner_id", "dataset_id", "dataset_version"],
            ["dataset_versions.owner_id", "dataset_versions.dataset_id", "dataset_versions.version"],
            name="fk_results_owner_ds_version",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["owner_id", "experiment_id"],
            ["experiments.owner_id", "experiments.id"],
            name="fk_results_owner_experiment",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(["job_id"], ["jobs.id"], name="fk_results_job", ondelete="SET NULL"),
        UniqueConstraint("job_id", name="uq_results_job_id"),
        Index("ix_results_owner_ds", "owner_id", "dataset_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    dataset_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    experiment_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    result_type: Mapped[str] = mapped_column(String(64), nullable=False)
    summary_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    artifact_relpath: Mapped[str | None] = mapped_column(String(512), nullable=True)
    artifact_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
