"""Initial OptiDemand Phase 7 schema (dialect-portable SQLite & PostgreSQL).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-29
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_JOB_STATUSES = (
    "('queued','waiting_resources','running','paused','completed','failed','cancelled')"
)


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("owner_id", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("current_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("owner_id", "id", name="uq_datasets_owner_id"),
        sa.CheckConstraint("current_version >= 1", name="ck_datasets_version_pos"),
    )
    op.create_index("ix_datasets_owner_created", "datasets", ["owner_id", "created_at"])

    op.create_table(
        "dataset_versions",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("dataset_id", sa.String(length=64), nullable=False),
        sa.Column("owner_id", sa.String(length=64), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("fingerprint_sha256", sa.String(length=64), nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("file_format", sa.String(length=16), nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=False),
        sa.Column("unique_series_count", sa.Integer(), nullable=False),
        sa.Column("date_min", sa.String(length=32), nullable=True),
        sa.Column("date_max", sa.String(length=32), nullable=True),
        sa.Column("column_mapping_json", sa.JSON(), nullable=False),
        sa.Column("validation_report_json", sa.JSON(), nullable=False),
        sa.Column("parquet_relpath", sa.String(length=512), nullable=False),
        sa.Column("parquet_sha256", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["owner_id", "dataset_id"],
            ["datasets.owner_id", "datasets.id"],
            name="fk_ds_versions_owner_dataset",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("dataset_id", "version", name="uq_ds_versions_ds_ver"),
        sa.UniqueConstraint("owner_id", "dataset_id", "version", name="uq_ds_versions_owner_ds_ver"),
        sa.CheckConstraint("version >= 1", name="ck_ds_versions_pos"),
        sa.CheckConstraint("row_count >= 0", name="ck_ds_versions_rows_nn"),
    )
    op.create_index("ix_ds_versions_dataset_id", "dataset_versions", ["dataset_id"])

    op.create_table(
        "experiments",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("owner_id", sa.String(length=64), nullable=False),
        sa.Column("dataset_id", sa.String(length=64), nullable=False),
        sa.Column("dataset_version", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=64), nullable=False),
        sa.Column("config_json", sa.JSON(), nullable=False),
        sa.Column("config_hash", sa.String(length=64), nullable=False),
        sa.Column("git_commit", sa.String(length=64), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["owner_id", "dataset_id"],
            ["datasets.owner_id", "datasets.id"],
            name="fk_experiments_owner_dataset",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["owner_id", "dataset_id", "dataset_version"],
            ["dataset_versions.owner_id", "dataset_versions.dataset_id", "dataset_versions.version"],
            name="fk_experiments_owner_ds_version",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("owner_id", "id", name="uq_experiments_owner_id"),
    )
    op.create_index("ix_experiments_owner_ds", "experiments", ["owner_id", "dataset_id"])

    op.create_table(
        "model_artifacts",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("owner_id", sa.String(length=64), nullable=False),
        sa.Column("experiment_id", sa.String(length=64), nullable=False),
        sa.Column("dataset_id", sa.String(length=64), nullable=False),
        sa.Column("dataset_version", sa.Integer(), nullable=False),
        sa.Column("model_name", sa.String(length=96), nullable=False),
        sa.Column("artifact_format", sa.String(length=32), nullable=False),
        sa.Column("artifact_relpath", sa.String(length=512), nullable=False),
        sa.Column("artifact_sha256", sa.String(length=64), nullable=False),
        sa.Column("metrics_json", sa.JSON(), nullable=False),
        sa.Column("feature_cols_json", sa.JSON(), nullable=False),
        sa.Column("train_rows", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["owner_id", "experiment_id"],
            ["experiments.owner_id", "experiments.id"],
            name="fk_models_owner_experiment",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["owner_id", "dataset_id", "dataset_version"],
            ["dataset_versions.owner_id", "dataset_versions.dataset_id", "dataset_versions.version"],
            name="fk_models_owner_ds_version",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("train_rows >= 0", name="ck_models_train_rows_nn"),
    )
    op.create_index("ix_models_owner_ds", "model_artifacts", ["owner_id", "dataset_id"])

    op.create_table(
        "jobs",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("owner_id", sa.String(length=64), nullable=False),
        sa.Column("dataset_id", sa.String(length=64), nullable=True),
        sa.Column("dataset_version", sa.Integer(), nullable=True),
        sa.Column("experiment_id", sa.String(length=64), nullable=True),
        sa.Column("job_type", sa.String(length=64), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        sa.Column("request_hash", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("stage", sa.String(length=64), nullable=False),
        sa.Column("progress_pct", sa.Float(), nullable=False, server_default="0"),
        sa.Column("elapsed_sec", sa.Float(), nullable=False, server_default="0"),
        sa.Column("eta_sec", sa.Float(), nullable=True),
        sa.Column("payload_json", sa.JSON(), nullable=False),
        sa.Column("checkpoint_relpath", sa.String(length=512), nullable=True),
        sa.Column("checkpoint_sha256", sa.String(length=64), nullable=True),
        sa.Column("checkpoint_schema_version", sa.String(length=16), nullable=True),
        sa.Column("log_relpath", sa.String(length=512), nullable=True),
        sa.Column("telemetry_json", sa.JSON(), nullable=True),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default="3"),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("pause_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("worker_pid", sa.Integer(), nullable=True),
        sa.Column("worker_token", sa.String(length=64), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["owner_id", "dataset_id", "dataset_version"],
            ["dataset_versions.owner_id", "dataset_versions.dataset_id", "dataset_versions.version"],
            name="fk_jobs_owner_ds_version",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["owner_id", "experiment_id"],
            ["experiments.owner_id", "experiments.id"],
            name="fk_jobs_owner_experiment",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("owner_id", "idempotency_key", name="uq_jobs_owner_idem"),
        sa.CheckConstraint(f"status IN {_JOB_STATUSES}", name="ck_jobs_status_valid"),
        sa.CheckConstraint("progress_pct >= 0 AND progress_pct <= 100", name="ck_jobs_prog_bounds"),
        sa.CheckConstraint("attempt_count >= 0", name="ck_jobs_attempts_nn"),
        sa.CheckConstraint("max_attempts >= 1", name="ck_jobs_max_attempts_pos"),
    )
    op.create_index("ix_jobs_status_created", "jobs", ["status", "created_at"])
    op.create_index("ix_jobs_owner_created", "jobs", ["owner_id", "created_at"])

    op.create_table(
        "job_events",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("job_id", sa.String(length=64), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("stage", sa.String(length=64), nullable=False),
        sa.Column("progress_pct", sa.Float(), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("telemetry_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], name="fk_job_events_job", ondelete="CASCADE"),
        sa.UniqueConstraint("job_id", "seq", name="uq_job_events_job_seq"),
    )
    op.create_index("ix_job_events_job_id", "job_events", ["job_id"])

    op.create_table(
        "results",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("owner_id", sa.String(length=64), nullable=False),
        sa.Column("dataset_id", sa.String(length=64), nullable=True),
        sa.Column("dataset_version", sa.Integer(), nullable=True),
        sa.Column("experiment_id", sa.String(length=64), nullable=True),
        sa.Column("job_id", sa.String(length=64), nullable=True),
        sa.Column("result_type", sa.String(length=64), nullable=False),
        sa.Column("summary_json", sa.JSON(), nullable=False),
        sa.Column("artifact_relpath", sa.String(length=512), nullable=True),
        sa.Column("artifact_sha256", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["owner_id", "dataset_id", "dataset_version"],
            ["dataset_versions.owner_id", "dataset_versions.dataset_id", "dataset_versions.version"],
            name="fk_results_owner_ds_version",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["owner_id", "experiment_id"],
            ["experiments.owner_id", "experiments.id"],
            name="fk_results_owner_experiment",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], name="fk_results_job", ondelete="SET NULL"),
        sa.UniqueConstraint("job_id", name="uq_results_job_id"),
    )
    op.create_index("ix_results_owner_ds", "results", ["owner_id", "dataset_id"])


def downgrade() -> None:
    op.drop_table("results")
    op.drop_table("job_events")
    op.drop_table("jobs")
    op.drop_table("model_artifacts")
    op.drop_table("experiments")
    op.drop_table("dataset_versions")
    op.drop_table("datasets")
