"""Custom dataset ingestion, versioning, EDA, and causal feature routes under /api/v1."""

from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from sqlalchemy.orm import Session

from optidemand.api.db.base import as_utc
from optidemand.api.db.models import Dataset, DatasetVersion
from optidemand.api.errors import APIError
from optidemand.api.repositories.datasets import DatasetRepository
from optidemand.api.repositories.experiments import ExperimentRepository
from optidemand.api.repositories.jobs import JobRepository
from optidemand.api.schemas.datasets import (
    ColumnMapping,
    DatasetListResponse,
    DatasetResponse,
    DatasetVersionResponse,
    FeatureBuildRequest,
    FeatureBuildResponse,
    LocalSourceImportRequest,
    LocalSourceItem,
    LocalSourceListResponse,
    LocalSourceRegisterRequest,
)
from optidemand.api.schemas.forecasting import SkuSeriesResponse
from optidemand.api.security import resolve_owner, validate_safe_id
from optidemand.api.services.analytics import (
    build_custom_features,
    compute_dataset_eda,
    compute_quality_examples,
    compute_sku_series,
    export_filtered_dataset_csv,
    list_dataset_skus,
)
from optidemand.api.services.forecasting import resolve_artifacts
from optidemand.api.services.ingestion import (
    ingest_and_validate_file,
    preview_upload_file,
    stream_upload_to_disk,
)
from optidemand.api.services.local_sources import (
    list_local_sources,
    register_local_source,
    resolve_source_for_import,
    unregister_local_source,
)

router = APIRouter(prefix="/datasets", tags=["Datasets"])


def _get_db(request: Request):
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


def _ver_to_resp(v: DatasetVersion) -> DatasetVersionResponse:
    return DatasetVersionResponse(
        id=v.id,
        dataset_id=v.dataset_id,
        version=v.version,
        fingerprint_sha256=v.fingerprint_sha256,
        original_filename=v.original_filename,
        file_format=v.file_format,
        row_count=v.row_count,
        unique_series_count=v.unique_series_count,
        date_min=v.date_min,
        date_max=v.date_max,
        column_mapping=v.column_mapping_json,
        validation_report=v.validation_report_json,
        parquet_sha256=v.parquet_sha256,
        created_at=as_utc(v.created_at),  # type: ignore[arg-type]
    )


def _ds_to_resp(ds: Dataset, latest: DatasetVersion | None = None) -> DatasetResponse:
    return DatasetResponse(
        id=ds.id,
        owner_id=ds.owner_id,
        name=ds.name,
        description=ds.description,
        current_version=ds.current_version,
        created_at=as_utc(ds.created_at),  # type: ignore[arg-type]
        updated_at=as_utc(ds.updated_at),  # type: ignore[arg-type]
        latest_version=_ver_to_resp(latest) if latest is not None else None,
    )


@router.get("/sample")
def download_sample_dataset(request: Request) -> FileResponse:
    p = request.app.state.settings.samples_dir / "custom_retail_sample.csv"
    if not p.exists():
        raise APIError(404, "sample_missing", "Sample CSV dataset not found.")
    return FileResponse(path=p, media_type="text/csv", filename="custom_retail_sample.csv")


@router.get("/schema")
def get_dataset_schema(request: Request) -> JSONResponse:
    p = request.app.state.settings.samples_dir / "custom_dataset_schema.json"
    if not p.exists():
        raise APIError(404, "schema_missing", "Canonical schema JSON not found.")
    return JSONResponse(content=json.loads(p.read_text(encoding="utf-8")))


@router.post("/preview")
async def preview_dataset_upload(
    request: Request,
    file: UploadFile = File(...),
    column_mapping_json: str | None = Form(default=None),
    _owner_id: str = Depends(resolve_owner),
) -> dict[str, Any]:
    """Non-committing pre-import preview returning sample rows, inferred types, mapping & invalid-row examples."""
    settings = request.app.state.settings
    storage = request.app.state.storage
    if column_mapping_json:
        try:
            raw_map = json.loads(column_mapping_json)
            if not isinstance(raw_map, dict):
                raise ValueError("column_mapping_json must be a JSON object.")
            mapping = ColumnMapping.model_validate(raw_map)
            explicit_fields = set(mapping.model_fields_set)
        except Exception as exc:
            raise APIError(422, "invalid_column_mapping", f"Invalid column_mapping_json: {exc}") from exc
    else:
        mapping = ColumnMapping()
        explicit_fields = set()

    tmp_dir = storage.base_dir / "_previews"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_tmp = tmp_dir / f"preview_{uuid.uuid4().hex[:12]}"
    fmt, clean_name, _ = await stream_upload_to_disk(file, raw_tmp, settings.max_upload_bytes)
    try:
        return preview_upload_file(
            raw_tmp,
            fmt=fmt,
            original_filename=clean_name,
            mapping=mapping,
            explicit_mapping_fields=explicit_fields,
            max_rows=settings.max_csv_rows,
            max_columns=settings.max_columns,
        )
    finally:
        if raw_tmp.exists():
            raw_tmp.unlink(missing_ok=True)


@router.post("/upload", response_model=DatasetResponse, status_code=201)
async def upload_dataset(
    request: Request,
    file: UploadFile = File(...),
    name: str = Form(..., min_length=1, max_length=160),
    description: str | None = Form(default=None, max_length=1000),
    column_mapping_json: str | None = Form(default=None),
    dataset_id: str | None = Form(default=None),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> DatasetResponse:
    """Upload & validate a CSV or Parquet demand dataset (creates new dataset or next version)."""
    settings = request.app.state.settings
    storage = request.app.state.storage
    repo = DatasetRepository(db)

    if column_mapping_json:
        try:
            raw_map = json.loads(column_mapping_json)
            if not isinstance(raw_map, dict):
                raise ValueError("column_mapping_json must be a JSON object.")
            mapping = ColumnMapping.model_validate(raw_map)
            explicit_fields = set(mapping.model_fields_set)
        except Exception as exc:
            raise APIError(422, "invalid_column_mapping", f"Invalid column_mapping_json: {exc}") from exc
    else:
        mapping = ColumnMapping()
        explicit_fields = set()

    if dataset_id:
        ds_id = validate_safe_id(dataset_id, "dataset_id")
        existing = repo.get_dataset(owner_id, ds_id)
        if existing is None:
            raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found for versioning.")
        next_ver = existing.current_version + 1
    else:
        existing = None
        ds_id = f"ds_{uuid.uuid4().hex[:16]}"
        next_ver = 1

    vdir = storage.dataset_version_dir(owner_id, ds_id, next_ver)
    raw_tmp = vdir / f"raw_upload_{uuid.uuid4().hex[:8]}"
    fmt, clean_name, _ = await stream_upload_to_disk(file, raw_tmp, settings.max_upload_bytes)
    parquet_path = vdir / "canonical.parquet"
    try:
        res = ingest_and_validate_file(
            raw_tmp,
            parquet_path,
            fmt=fmt,
            original_filename=clean_name,
            mapping=mapping,
            explicit_mapping_fields=explicit_fields,
            max_rows=settings.max_csv_rows,
            max_columns=settings.max_columns,
        )
    except Exception:
        if raw_tmp.exists():
            raw_tmp.unlink(missing_ok=True)
        if parquet_path.exists():
            parquet_path.unlink(missing_ok=True)
        raise
    finally:
        if raw_tmp.exists():
            raw_tmp.unlink(missing_ok=True)

    pq_rel = storage.relpath(parquet_path)
    if existing is None:
        ds, ver = repo.create_dataset_with_version(
            owner_id=owner_id,
            dataset_id=ds_id,
            name=name.strip(),
            description=description,
            fingerprint_sha256=res.fingerprint_sha256,
            original_filename=res.original_filename,
            file_format=res.file_format,
            row_count=res.row_count,
            unique_series_count=res.unique_series_count,
            date_min=res.date_min,
            date_max=res.date_max,
            column_mapping=res.column_mapping,
            validation_report=res.validation_report,
            parquet_relpath=pq_rel,
            parquet_sha256=res.parquet_sha256,
        )
    else:
        ver = repo.add_version(
            owner_id=owner_id,
            dataset=existing,
            fingerprint_sha256=res.fingerprint_sha256,
            original_filename=res.original_filename,
            file_format=res.file_format,
            row_count=res.row_count,
            unique_series_count=res.unique_series_count,
            date_min=res.date_min,
            date_max=res.date_max,
            column_mapping=res.column_mapping,
            validation_report=res.validation_report,
            parquet_relpath=pq_rel,
            parquet_sha256=res.parquet_sha256,
            new_version=next_ver,
        )
        ds = existing
    return _ds_to_resp(ds, ver)


@router.get("", response_model=DatasetListResponse)
def list_datasets(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> DatasetListResponse:
    repo = DatasetRepository(db)
    rows, total = repo.list_datasets(owner_id, limit=limit, offset=offset)
    items = [_ds_to_resp(ds, repo.get_version(owner_id, ds.id, ds.current_version)) for ds in rows]
    return DatasetListResponse(items=items, total=total)


@router.get("/local", response_model=LocalSourceListResponse)
def get_local_datasets(
    request: Request,
    owner_id: str = Depends(resolve_owner),
) -> LocalSourceListResponse:
    """List auto-discovered files under data/external_test/ and user-registered local paths with live health checks."""
    settings = request.app.state.settings
    rows = list_local_sources(
        owner_id,
        settings.local_datasets_dir,
        settings.storage_dir,
        max_rows=settings.max_csv_rows,
        max_upload_bytes=settings.max_upload_bytes,
    )
    items = [LocalSourceItem(**r) for r in rows]
    ready_count = sum(1 for item in items if item.status == "ready")
    return LocalSourceListResponse(
        local_dir=str(settings.local_datasets_dir),
        items=items,
        total=len(items),
        ready_count=ready_count,
        issue_count=len(items) - ready_count,
        container_mode=settings.container_mode,
        arbitrary_paths_allowed=settings.can_register_arbitrary_paths,
        import_dir_hint=settings.import_dir_hint,
    )


@router.post("/local/register", response_model=LocalSourceItem, status_code=201)
def register_local_dataset(
    body: LocalSourceRegisterRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
) -> LocalSourceItem:
    """Validate and register an absolute local CSV/Parquet path so it appears in the UI dataset switcher."""
    settings = request.app.state.settings
    raw_map: dict[str, str] | None = None
    if body.column_mapping is not None:
        raw_map = {
            k: v
            for k, v in body.column_mapping.model_dump(exclude_unset=True).items()
            if isinstance(v, str)
        }
    rec = register_local_source(
        owner_id,
        settings.storage_dir,
        settings.local_datasets_dir,
        raw_path=body.path,
        name=body.name,
        suggested_mapping=raw_map,
        is_local_dev=settings.can_register_arbitrary_paths,
        max_rows=settings.max_csv_rows,
        max_upload_bytes=settings.max_upload_bytes,
    )
    return LocalSourceItem(**rec)


@router.delete("/local/{source_id}", status_code=204)
def delete_local_dataset_source(
    source_id: str,
    request: Request,
    owner_id: str = Depends(resolve_owner),
) -> None:
    """Unregister a custom local path (never deletes the user's file on disk)."""
    sid = validate_safe_id(source_id, "source_id")
    unregister_local_source(owner_id, request.app.state.settings.storage_dir, sid)


@router.post("/local/{source_id}/import", response_model=DatasetResponse, status_code=201)
def import_local_dataset(
    source_id: str,
    request: Request,
    body: LocalSourceImportRequest | None = None,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> DatasetResponse:
    """Validate and import a discovered or registered local CSV/Parquet file into the managed DB."""
    from pathlib import Path

    sid = validate_safe_id(source_id, "source_id")
    settings = request.app.state.settings
    storage = request.app.state.storage
    repo = DatasetRepository(db)

    src, default_map, default_explicit = resolve_source_for_import(
        owner_id,
        settings.local_datasets_dir,
        settings.storage_dir,
        sid,
        max_rows=settings.max_csv_rows,
        max_upload_bytes=settings.max_upload_bytes,
    )
    req_body = body or LocalSourceImportRequest()
    if req_body.column_mapping is not None:
        mapping = req_body.column_mapping
        explicit_fields = set(mapping.model_fields_set)
    else:
        mapping = default_map
        explicit_fields = default_explicit

    if req_body.dataset_id:
        ds_id = validate_safe_id(req_body.dataset_id, "dataset_id")
        existing = repo.get_dataset(owner_id, ds_id)
        if existing is None:
            raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found for versioning.")
        next_ver = existing.current_version + 1
    else:
        existing = None
        ds_id = f"ds_{uuid.uuid4().hex[:16]}"
        next_ver = 1

    raw_path = Path(src["path"])
    fmt = "parquet" if raw_path.suffix.lower() == ".parquet" else "csv"
    vdir = storage.dataset_version_dir(owner_id, ds_id, next_ver)
    parquet_path = vdir / "canonical.parquet"
    try:
        res = ingest_and_validate_file(
            raw_path,
            parquet_path,
            fmt=fmt,
            original_filename=raw_path.name,
            mapping=mapping,
            explicit_mapping_fields=explicit_fields,
            max_rows=settings.max_csv_rows,
            max_columns=settings.max_columns,
        )
    except Exception:
        if parquet_path.exists():
            parquet_path.unlink(missing_ok=True)
        raise

    pq_rel = storage.relpath(parquet_path)
    ds_name = (req_body.name or "").strip() or src["name"]
    ds_desc = req_body.description if req_body.description is not None else src.get("description")
    if existing is None:
        ds, ver = repo.create_dataset_with_version(
            owner_id=owner_id,
            dataset_id=ds_id,
            name=ds_name,
            description=ds_desc,
            fingerprint_sha256=res.fingerprint_sha256,
            original_filename=res.original_filename,
            file_format=res.file_format,
            row_count=res.row_count,
            unique_series_count=res.unique_series_count,
            date_min=res.date_min,
            date_max=res.date_max,
            column_mapping=res.column_mapping,
            validation_report=res.validation_report,
            parquet_relpath=pq_rel,
            parquet_sha256=res.parquet_sha256,
        )
    else:
        ver = repo.add_version(
            owner_id=owner_id,
            dataset=existing,
            fingerprint_sha256=res.fingerprint_sha256,
            original_filename=res.original_filename,
            file_format=res.file_format,
            row_count=res.row_count,
            unique_series_count=res.unique_series_count,
            date_min=res.date_min,
            date_max=res.date_max,
            column_mapping=res.column_mapping,
            validation_report=res.validation_report,
            parquet_relpath=pq_rel,
            parquet_sha256=res.parquet_sha256,
            new_version=next_ver,
        )
        ds = existing
    return _ds_to_resp(ds, ver)


@router.get("/{dataset_id}", response_model=DatasetResponse)
def get_dataset(
    dataset_id: str,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> DatasetResponse:
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    repo = DatasetRepository(db)
    ds = repo.get_dataset(owner_id, ds_id)
    if ds is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    return _ds_to_resp(ds, repo.get_version(owner_id, ds_id, ds.current_version))


@router.get("/{dataset_id}/versions", response_model=list[DatasetVersionResponse])
def list_dataset_versions(
    dataset_id: str,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> list[DatasetVersionResponse]:
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    repo = DatasetRepository(db)
    if repo.get_dataset(owner_id, ds_id) is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    return [_ver_to_resp(v) for v in repo.list_versions(owner_id, ds_id)]


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(
    dataset_id: str,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> None:
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    repo = DatasetRepository(db)
    if not repo.delete_dataset(owner_id, ds_id):
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    request.app.state.storage.delete_dataset_dir(owner_id, ds_id)


@router.get("/{dataset_id}/eda")
def get_dataset_eda(
    dataset_id: str,
    request: Request,
    version: int | None = Query(None, ge=1),
    start_date: str | None = Query(None),
    end_date: str | None = Query(None),
    stores: str | None = Query(None, description="Comma-separated store_id filter."),
    categories: str | None = Query(None, description="Comma-separated category filter."),
    q: str | None = Query(None, description="Substring match on store_id or item_id."),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    storage = request.app.state.storage
    if not storage.verify_sha256(ver.parquet_relpath, ver.parquet_sha256):
        raise APIError(409, "artifact_integrity_error", "Canonical Parquet SHA-256 mismatch.")
    eda = compute_dataset_eda(
        storage.resolve_safe(ver.parquet_relpath),
        start_date=start_date,
        end_date=end_date,
        stores=stores,
        categories=categories,
        q=q,
    )
    eda["dataset_id"] = ds_id
    eda["dataset_version"] = ver.version
    return eda


@router.get("/{dataset_id}/series", response_model=SkuSeriesResponse, response_model_exclude_unset=True)
def get_dataset_sku_series(
    dataset_id: str,
    request: Request,
    version: int | None = Query(None, ge=1),
    store_id: str | None = Query(None),
    item_id: str | None = Query(None),
    history_days: int = Query(90, ge=7, le=365),
    include_val_pred: bool = Query(True),
    include_extension: bool = Query(False),
    model_artifact_id: str | None = Query(None),
    horizon_days: int = Query(14, ge=1, le=28),
    model_name: str | None = Query(None),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    """Return date-aligned SKU history (gaps as null!) with optional matching validation & future forecasts."""
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    storage = request.app.state.storage
    path, catalog, bundles = resolve_artifacts(storage, ExperimentRepository(db), ver,
                                               model_name=model_name, model_artifact_id=model_artifact_id)
    out = compute_sku_series(
        path, bundles, catalog=catalog, include_extension=include_extension,
        store_id=store_id,
        item_id=item_id,
        history_days=history_days,
        include_val_pred=include_val_pred,
        horizon_days=horizon_days,
    )
    out["dataset_id"] = ds_id
    out["dataset_version"] = ver.version
    return out


@router.get("/{dataset_id}/skus")
def search_dataset_skus(
    dataset_id: str,
    request: Request,
    version: int | None = Query(None, ge=1),
    q: str | None = Query(None, max_length=120, description="Partial case-insensitive search on store_id or item_id."),
    store: str | None = Query(None, max_length=120),
    category: str | None = Query(None, max_length=120),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    """Scalable server-side SKU search, store/category filtering, and pagination."""
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    storage = request.app.state.storage
    if not storage.verify_sha256(ver.parquet_relpath, ver.parquet_sha256):
        raise APIError(409, "artifact_integrity_error", "Canonical Parquet SHA-256 mismatch.")
    out = list_dataset_skus(
        storage.resolve_safe(ver.parquet_relpath),
        catalog_key=(owner_id, ds_id, ver.version, ver.parquet_sha256),
        q=q,
        store=store,
        category=category,
        limit=limit,
        offset=offset,
    )
    out["dataset_id"] = ds_id
    out["dataset_version"] = ver.version
    return out


@router.get("/{dataset_id}/quality-examples")
def get_dataset_quality_examples(
    dataset_id: str,
    request: Request,
    version: int | None = Query(None, ge=1),
    compare_version: int | None = Query(None, ge=1),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    """Return sample missing-date gaps, zero-sales rows, missing-price rows, and optional version diff."""
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    repo = DatasetRepository(db)
    ver = repo.get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    storage = request.app.state.storage
    if not storage.verify_sha256(ver.parquet_relpath, ver.parquet_sha256):
        raise APIError(409, "artifact_integrity_error", "Canonical Parquet SHA-256 mismatch.")
    cmp_meta = None
    if compare_version is not None:
        cver = repo.get_version(owner_id, ds_id, compare_version)
        if cver is None:
            raise APIError(404, "dataset_version_not_found", f"Compare version {compare_version} not found.")
        cmp_meta = _ver_to_resp(cver).model_dump(mode="json")
    out = compute_quality_examples(
        storage.resolve_safe(ver.parquet_relpath),
        _ver_to_resp(ver).model_dump(mode="json"),
        cmp_meta,
    )
    out["dataset_id"] = ds_id
    out["dataset_version"] = ver.version
    return out


@router.get("/{dataset_id}/export-filtered")
def export_filtered_dataset(
    dataset_id: str,
    request: Request,
    version: int | None = Query(None, ge=1),
    start_date: str | None = Query(None),
    end_date: str | None = Query(None),
    stores: str | None = Query(None),
    categories: str | None = Query(None),
    q: str | None = Query(None),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> Response:
    """Download filtered canonical dataset slice as formula-neutralized CSV (max 50,000 rows)."""
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    storage = request.app.state.storage
    if not storage.verify_sha256(ver.parquet_relpath, ver.parquet_sha256):
        raise APIError(409, "artifact_integrity_error", "Canonical Parquet SHA-256 mismatch.")
    csv_text, row_count = export_filtered_dataset_csv(
        storage.resolve_safe(ver.parquet_relpath),
        start_date=start_date,
        end_date=end_date,
        stores=stores,
        categories=categories,
        q=q,
    )
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{ds_id}_v{ver.version}_filtered.csv"',
            "X-Export-Row-Count": str(row_count),
            "X-Export-Truncated": "false",
        },
    )


@router.post("/{dataset_id}/features")
def generate_features(
    dataset_id: str,
    body: FeatureBuildRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
):
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, body.version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    if body.run_async:
        job, created = JobRepository(db).submit_job(
            owner_id=owner_id,
            job_type="feature_build",
            dataset_id=ds_id,
            dataset_version=ver.version,
            payload=body.model_dump(exclude={"run_async", "idempotency_key"}),
            idempotency_key=body.idempotency_key,
        )
        return JSONResponse(status_code=202 if created else 200, content={"job_id": job.id, "status": job.status})

    storage = request.app.state.storage
    if not storage.verify_sha256(ver.parquet_relpath, ver.parquet_sha256):
        raise APIError(409, "artifact_integrity_error", "Canonical Parquet SHA-256 mismatch.")
    vdir = storage.dataset_version_dir(owner_id, ds_id, ver.version)
    feat_path = vdir / "features.parquet"
    summary = build_custom_features(
        storage.resolve_safe(ver.parquet_relpath),
        feat_path,
        include_price_features=body.include_price_features,
        include_calendar_features=body.include_calendar_features,
        include_intermittency_features=body.include_intermittency_features,
    )
    res_rec = ExperimentRepository(db).create_result(
        owner_id=owner_id,
        dataset_id=ds_id,
        dataset_version=ver.version,
        result_type="features",
        summary=summary,
        artifact_relpath=storage.relpath(feat_path),
        artifact_sha256=summary["artifact_sha256"],
    )
    return FeatureBuildResponse(
        dataset_id=ds_id,
        dataset_version=ver.version,
        result_id=res_rec.id,
        **summary,
    )
