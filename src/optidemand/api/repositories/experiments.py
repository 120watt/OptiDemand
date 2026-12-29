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
    def __init__(self, db: Session, *, defer_commit: bool = False) -> None:
        self.db = db
        self.defer_commit = defer_commit

    def _save(self, record: Experiment | ModelArtifact | ResultRecord) -> None:
        self.db.add(record)
        if self.defer_commit:
            self.db.flush()
        else:
            self.db.commit()
            self.db.refresh(record)

    def create_experiment(
        self,
        *,
        owner_id: str,
        dataset_id: str,
        dataset_version: int,
        kind: str,
        config: dict[str, Any],
        status: str = "completed",
        experiment_id: str | None = None,
    ) -> Experiment:
        exp = Experiment(
            id=experiment_id or f"exp_{uuid.uuid4().hex[:20]}",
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
        self._save(exp)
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
        self._save(ma)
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
        return list(self.db.execute(stmt.order_by(ModelArtifact.created_at.desc(), ModelArtifact.id.desc())).scalars())

    def select_models(
        self, owner_id: str, dataset_id: str, version: int, *,
        model_name: str | None = None, model_artifact_id: str | None = None,
        latest_only: bool = True,
    ) -> list[ModelArtifact]:
        """Select in one scoped snapshot. Explicit IDs may refer to older runs."""
        from optidemand.api.errors import APIError
        from optidemand.api.schemas.forecasting import SUPPORTED_MODELS

        rows = self.list_models(owner_id, dataset_id, version)
        if model_artifact_id is not None:
            row = next((r for r in rows if r.id == model_artifact_id), None)
            if row is None:
                raise APIError(404, "artifact_not_found", "Model artifact not found in this dataset version.")
            if model_name is not None and row.model_name != model_name:
                raise APIError(422, "artifact_model_mismatch", "Artifact does not belong to the requested model.")
            return [row]
        if model_name is not None:
            if model_name not in SUPPORTED_MODELS:
                raise APIError(400, "unsupported_model", f"Unsupported model '{model_name}'.")
            rows = [r for r in rows if r.model_name == model_name]
        if not latest_only:
            return rows
        latest: dict[str, ModelArtifact] = {}
        for row in rows:
            latest.setdefault(row.model_name, row)
        return list(latest.values())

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
        return self.db.execute(stmt.order_by(ModelArtifact.created_at.desc(), ModelArtifact.id.desc()).limit(1)).scalar_one_or_none()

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
        self._save(rec)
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
    """Legacy path adapter for inventory. Never consult a different model on a miss."""
    from optidemand.api.errors import APIError
    from optidemand.api.repositories.datasets import DatasetRepository
    from optidemand.api.services.forecasting import resolve_artifacts

    ver = DatasetRepository(exp_repo.db).get_version(owner_id, dataset_id, dataset_version)
    if ver is None:
        raise APIError(404, "dataset_not_found", "Dataset version not found.")
    _, _, bundles = resolve_artifacts(storage, exp_repo, ver, model_name=preferred_model, single=True)
    if bundles:
        return bundles[0].primary.parent
    # Avoid reading loose legacy files in the old shared models directory.
    return fallback_dir / ".no-published-model"
