"""Dataset and version persistence with strict owner isolation."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from optidemand.api.db.base import utc_now
from optidemand.api.db.models import Dataset, DatasetVersion


class DatasetRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def get_dataset(self, owner_id: str, dataset_id: str) -> Dataset | None:
        return self.db.execute(
            select(Dataset).where(Dataset.owner_id == owner_id, Dataset.id == dataset_id)
        ).scalar_one_or_none()

    def list_datasets(self, owner_id: str, limit: int = 50, offset: int = 0) -> tuple[list[Dataset], int]:
        total = int(
            self.db.execute(select(func.count()).select_from(Dataset).where(Dataset.owner_id == owner_id)).scalar_one()
        )
        rows = list(
            self.db.execute(
                select(Dataset)
                .where(Dataset.owner_id == owner_id)
                .order_by(Dataset.created_at.desc())
                .offset(offset)
                .limit(limit)
            ).scalars()
        )
        return rows, total

    def get_version(self, owner_id: str, dataset_id: str, version: int | None = None) -> DatasetVersion | None:
        ds = self.get_dataset(owner_id, dataset_id)
        if ds is None:
            return None
        target_v = ds.current_version if version is None else int(version)
        return self.db.execute(
            select(DatasetVersion).where(
                DatasetVersion.owner_id == owner_id,
                DatasetVersion.dataset_id == dataset_id,
                DatasetVersion.version == target_v,
            )
        ).scalar_one_or_none()

    def list_versions(self, owner_id: str, dataset_id: str) -> list[DatasetVersion]:
        return list(
            self.db.execute(
                select(DatasetVersion)
                .where(DatasetVersion.owner_id == owner_id, DatasetVersion.dataset_id == dataset_id)
                .order_by(DatasetVersion.version.desc())
            ).scalars()
        )

    def create_dataset_with_version(
        self,
        *,
        owner_id: str,
        dataset_id: str,
        name: str,
        description: str | None,
        fingerprint_sha256: str,
        original_filename: str,
        file_format: str,
        row_count: int,
        unique_series_count: int,
        date_min: str | None,
        date_max: str | None,
        column_mapping: dict[str, Any],
        validation_report: dict[str, Any],
        parquet_relpath: str,
        parquet_sha256: str,
    ) -> tuple[Dataset, DatasetVersion]:
        now = utc_now()
        ds = Dataset(
            id=dataset_id,
            owner_id=owner_id,
            name=name,
            description=description,
            current_version=1,
            created_at=now,
            updated_at=now,
        )
        ver = DatasetVersion(
            id=f"dsv_{uuid.uuid4().hex[:20]}",
            dataset_id=dataset_id,
            owner_id=owner_id,
            version=1,
            fingerprint_sha256=fingerprint_sha256,
            original_filename=original_filename,
            file_format=file_format,
            row_count=row_count,
            unique_series_count=unique_series_count,
            date_min=date_min,
            date_max=date_max,
            column_mapping_json=column_mapping,
            validation_report_json=validation_report,
            parquet_relpath=parquet_relpath,
            parquet_sha256=parquet_sha256,
            created_at=now,
        )
        self.db.add(ds)
        self.db.flush()
        self.db.add(ver)
        self.db.commit()
        self.db.refresh(ds)
        self.db.refresh(ver)
        return ds, ver

    def add_version(
        self,
        *,
        owner_id: str,
        dataset: Dataset,
        fingerprint_sha256: str,
        original_filename: str,
        file_format: str,
        row_count: int,
        unique_series_count: int,
        date_min: str | None,
        date_max: str | None,
        column_mapping: dict[str, Any],
        validation_report: dict[str, Any],
        parquet_relpath: str,
        parquet_sha256: str,
        new_version: int,
    ) -> DatasetVersion:
        now = utc_now()
        ver = DatasetVersion(
            id=f"dsv_{uuid.uuid4().hex[:20]}",
            dataset_id=dataset.id,
            owner_id=owner_id,
            version=new_version,
            fingerprint_sha256=fingerprint_sha256,
            original_filename=original_filename,
            file_format=file_format,
            row_count=row_count,
            unique_series_count=unique_series_count,
            date_min=date_min,
            date_max=date_max,
            column_mapping_json=column_mapping,
            validation_report_json=validation_report,
            parquet_relpath=parquet_relpath,
            parquet_sha256=parquet_sha256,
            created_at=now,
        )
        self.db.add(ver)
        dataset.current_version = new_version
        dataset.updated_at = now
        self.db.commit()
        self.db.refresh(ver)
        return ver

    def delete_dataset(self, owner_id: str, dataset_id: str) -> bool:
        ds = self.get_dataset(owner_id, dataset_id)
        if ds is None:
            return False
        self.db.delete(ds)
        self.db.commit()
        return True
