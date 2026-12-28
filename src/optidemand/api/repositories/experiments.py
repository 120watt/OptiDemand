"""Persistence repository for experiments, model artifacts, and results."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from optidemand.api.db.base import utc_now
from optidemand.api.db.models import Experiment, ModelArtifact, ResultRecord
from optidemand.evaluation.registry import current_git_commit


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return str(obj)


def to_json_safe(payload: Any) -> Any:
    return json.loads(json.dumps(payload, default=_json_default))


def canonical_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=_json_default).encode("utf-8")).hexdigest()


class ExperimentRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create_experiment(
        self,
        *,
        owner_id: str,
        dataset_id: str,
        dataset_version: int,
        kind: str,
        config: dict[str, Any],
        status: str = "completed",
    ) -> Experiment:
        exp = Experiment(
            id=f"exp_{uuid.uuid4().hex[:20]}",
            owner_id=owner_id,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            kind=kind,
            config_json=config,
            config_hash=canonical_hash(config),
            git_commit=current_git_commit(),
            status=status,
            created_at=utc_now(),
        )
        self.db.add(exp)
        self.db.commit()
        self.db.refresh(exp)
        return exp

    def create_model_artifact(
        self,
        *,
        owner_id: str,
        experiment_id: str,
        dataset_id: str,
        dataset_version: int,
        model_name: str,
        artifact_format: str,
        artifact_relpath: str,
        artifact_sha256: str,
        metrics: dict[str, Any],
        feature_cols: list[str],
        train_rows: int,
    ) -> ModelArtifact:
        ma = ModelArtifact(
            id=f"mdl_{uuid.uuid4().hex[:20]}",
            owner_id=owner_id,
            experiment_id=experiment_id,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            model_name=model_name,
            artifact_format=artifact_format,
            artifact_relpath=artifact_relpath,
            artifact_sha256=artifact_sha256,
            metrics_json=metrics,
            feature_cols_json=feature_cols,
            train_rows=train_rows,
            created_at=utc_now(),
        )
        self.db.add(ma)
        self.db.commit()
        self.db.refresh(ma)
        return ma

    def list_models(
        self,
        owner_id: str,
        dataset_id: str,
        version: int | None = None,
    ) -> list[ModelArtifact]:
        stmt = select(ModelArtifact).where(
            ModelArtifact.owner_id == owner_id,
            ModelArtifact.dataset_id == dataset_id,
        )
        if version is not None:
            stmt = stmt.where(ModelArtifact.dataset_version == version)
        return list(self.db.execute(stmt.order_by(ModelArtifact.created_at.desc())).scalars())

    def get_latest_model(
        self,
        owner_id: str,
        dataset_id: str,
        dataset_version: int,
        model_name: str | None = None,
    ) -> ModelArtifact | None:
        stmt = select(ModelArtifact).where(
            ModelArtifact.owner_id == owner_id,
            ModelArtifact.dataset_id == dataset_id,
            ModelArtifact.dataset_version == dataset_version,
        )
        if model_name is not None:
            stmt = stmt.where(ModelArtifact.model_name == model_name)
        return self.db.execute(stmt.order_by(ModelArtifact.created_at.desc()).limit(1)).scalar_one_or_none()

    def create_result(
        self,
        *,
        owner_id: str,
        result_type: str,
        summary: dict[str, Any],
        dataset_id: str | None = None,
        dataset_version: int | None = None,
        experiment_id: str | None = None,
        job_id: str | None = None,
        artifact_relpath: str | None = None,
        artifact_sha256: str | None = None,
    ) -> ResultRecord:
        rec = ResultRecord(
            id=f"res_{uuid.uuid4().hex[:20]}",
            owner_id=owner_id,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            experiment_id=experiment_id,
            job_id=job_id,
            result_type=result_type,
            summary_json=to_json_safe(summary),
            artifact_relpath=artifact_relpath,
            artifact_sha256=artifact_sha256,
            created_at=utc_now(),
        )
        self.db.add(rec)
        self.db.commit()
        self.db.refresh(rec)
        return rec

    def get_result(self, owner_id: str, result_id: str) -> ResultRecord | None:
        return self.db.execute(
            select(ResultRecord).where(ResultRecord.owner_id == owner_id, ResultRecord.id == result_id)
        ).scalar_one_or_none()

    def get_result_by_job(self, owner_id: str, job_id: str) -> ResultRecord | None:
        return self.db.execute(
            select(ResultRecord).where(ResultRecord.owner_id == owner_id, ResultRecord.job_id == job_id)
        ).scalar_one_or_none()


def resolve_published_models_dir(
    storage,
    exp_repo: ExperimentRepository,
    owner_id: str,
    dataset_id: str,
    dataset_version: int,
    preferred_model: str | None,
    fallback_dir: Path,
) -> Path:
    """Return the fenced published model artifact directory for standalone downstream jobs & endpoints.

    Checks ONLY committed ModelArtifact rows (never uncommitted attempt directories).
    If a committed ModelArtifact row exists, its SHA-256 MUST be present and valid; otherwise
    raises HTTP 409 (`artifact_integrity_error`) instead of falling back to an unverified path.
    Returns `fallback_dir` only when no ModelArtifact rows exist yet (e.g. untrained dataset).
    """
    from optidemand.api.errors import APIError

    candidates = [preferred_model, None] if preferred_model else [None]
    for mname in candidates:
        ma = exp_repo.get_latest_model(owner_id, dataset_id, dataset_version, model_name=mname)
        if ma is None:
            continue
        if not ma.artifact_relpath or not ma.artifact_sha256:
            raise APIError(409, "artifact_integrity_error", "Published model artifact is missing path or SHA-256 digest.")
        art_path = storage.resolve_safe(ma.artifact_relpath)
        if not art_path.exists() or not storage.verify_sha256(ma.artifact_relpath, ma.artifact_sha256):
            raise APIError(409, "artifact_integrity_error", "Published model artifact failed SHA-256 integrity verification.")
        return art_path.parent
    return fallback_dir
