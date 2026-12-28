"""Persistent background job routes: submit, poll, SSE stream, logs, pause/resume/cancel/retry, result."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError
from sqlalchemy.orm import Session

from optidemand.api.db.base import as_utc
from optidemand.api.db.models import TERMINAL_JOB_STATUSES, Job
from optidemand.api.errors import APIError
from optidemand.api.repositories.datasets import DatasetRepository
from optidemand.api.repositories.experiments import ExperimentRepository
from optidemand.api.repositories.jobs import JobRepository
from optidemand.api.schemas.jobs import (
    JobActionResponse,
    JobListResponse,
    JobResponse,
    JobSubmitRequest,
    format_pydantic_validation_errors,
    validate_typed_job_payload,
)
from optidemand.api.security import resolve_owner, validate_safe_id

router = APIRouter(prefix="/jobs", tags=["Background Jobs"])


def _get_db(request: Request):
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


def _job_to_resp(job: Job, result_id: str | None) -> JobResponse:
    return JobResponse(
        id=job.id,
        owner_id=job.owner_id,
        dataset_id=job.dataset_id,
        dataset_version=job.dataset_version,
        experiment_id=job.experiment_id,
        job_type=job.job_type,
        idempotency_key=job.idempotency_key,
        request_hash=job.request_hash,
        status=job.status,
        stage=job.stage,
        progress_pct=job.progress_pct,
        elapsed_sec=job.elapsed_sec,
        eta_sec=job.eta_sec,
        attempt_count=job.attempt_count,
        max_attempts=job.max_attempts,
        error_message=job.error_message,
        cancel_requested=job.cancel_requested,
        pause_requested=job.pause_requested,
        telemetry=job.telemetry_json,
        result_id=result_id,
        has_checkpoint=bool(job.checkpoint_relpath and job.checkpoint_sha256),
        created_at=as_utc(job.created_at),  # type: ignore[arg-type]
        started_at=as_utc(job.started_at),
        finished_at=as_utc(job.finished_at),
        updated_at=as_utc(job.updated_at),  # type: ignore[arg-type]
    )


@router.post("", response_model=JobResponse, status_code=202)
def submit_job(
    body: JobSubmitRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
):
    ds_id = None
    ds_ver = None
    if body.dataset_id:
        ds_id = validate_safe_id(body.dataset_id, "dataset_id")
        ver = DatasetRepository(db).get_version(owner_id, ds_id, body.dataset_version)
        if ver is None:
            raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
        ds_ver = ver.version

    # Reject internal/debug payload keys outside test environment (Review 016 H6)
    is_test_env = request.app.state.settings.environment.lower() == "test"
    if not is_test_env:
        bad_keys = [k for k in body.payload if str(k).startswith("_")]
        if bad_keys:
            raise APIError(422, "forbidden_payload_key", "Internal '_' payload keys are not permitted.")

    # Strict typed nested payload validation (Phase 7G — rejects unknown fields like `min_fill_rate`!)
    try:
        validated_payload = validate_typed_job_payload(
            body.job_type,
            body.payload,
            allow_test_debug_keys=is_test_env,
        )
    except ValidationError as exc:
        clean_errs = format_pydantic_validation_errors(exc)
        first_hint = next((e["hint"] for e in clean_errs if "hint" in e), None)
        msg = (
            f"Invalid payload for job_type='{body.job_type}': {first_hint}"
            if first_hint
            else f"Invalid payload for job_type='{body.job_type}'. Inspect error.details for accepted fields."
        )
        raise APIError(422, "invalid_job_payload", msg, clean_errs) from exc

    repo = JobRepository(db)
    job, created = repo.submit_job(
        owner_id=owner_id,
        job_type=body.job_type,
        dataset_id=ds_id,
        dataset_version=ds_ver,
        payload=validated_payload,
        idempotency_key=body.idempotency_key,
        max_attempts=body.max_attempts,
    )
    resp = _job_to_resp(job, repo.get_result_id(job.id))
    return JSONResponse(status_code=202 if created else 200, content=resp.model_dump(mode="json"))


@router.get("", response_model=JobListResponse)
def list_jobs(
    status: str | None = Query(None),
    dataset_id: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> JobListResponse:
    repo = JobRepository(db)
    rows, total = repo.list_jobs(owner_id, status=status, dataset_id=dataset_id, limit=limit, offset=offset)
    return JobListResponse(
        items=[_job_to_resp(j, repo.get_result_id(j.id)) for j in rows],
        total=total,
    )


@router.get("/{job_id}", response_model=JobResponse)
def get_job(
    job_id: str,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> JobResponse:
    jid = validate_safe_id(job_id, "job_id")
    repo = JobRepository(db)
    job = repo.get_job(owner_id, jid)
    if job is None:
        raise APIError(404, "job_not_found", f"Job '{jid}' not found.")
    return _job_to_resp(job, repo.get_result_id(jid))


@router.get("/{job_id}/events")
async def stream_job_events(
    job_id: str,
    request: Request,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    after_seq: int = Query(default=0, ge=0),
    owner_id: str = Depends(resolve_owner),
) -> StreamingResponse:
    """SSE live event stream supporting Last-Event-ID replay without holding DB transactions open."""
    jid = validate_safe_id(job_id, "job_id")
    settings = request.app.state.settings
    factory = request.app.state.session_factory

    db0 = factory()
    try:
        if JobRepository(db0).get_job(owner_id, jid) is None:
            raise APIError(404, "job_not_found", f"Job '{jid}' not found.")
    finally:
        db0.close()

    start_seq = after_seq
    if last_event_id and last_event_id.isdigit():
        start_seq = max(start_seq, int(last_event_id))

    async def _gen() -> AsyncGenerator[str, None]:
        cursor = start_seq
        t_start = time.monotonic()
        last_hb = t_start
        while True:
            if await request.is_disconnected():
                break
            db = factory()
            try:
                repo = JobRepository(db)
                events = repo.list_events(jid, after_seq=cursor, limit=100)
                job = repo.get_job(owner_id, jid)
                st = job.status if job else "missing"
            finally:
                db.close()

            for ev in events:
                cursor = ev.seq
                payload = {
                    "seq": ev.seq,
                    "status": ev.status,
                    "stage": ev.stage,
                    "progress_pct": ev.progress_pct,
                    "message": ev.message,
                    "telemetry": ev.telemetry_json,
                    "created_at": as_utc(ev.created_at).isoformat() if ev.created_at else None,
                }
                yield f"id: {ev.seq}\nevent: progress\ndata: {json.dumps(payload)}\n\n"

            # Drain ALL pages before closing SSE on terminal/paused states (Review 016 M3)
            if len(events) == 100:
                continue

            if st in TERMINAL_JOB_STATUSES or st == "paused" or st == "missing":
                yield f"event: end\ndata: {json.dumps({'status': st, 'last_seq': cursor})}\n\n"
                break

            now = time.monotonic()
            if now - last_hb >= settings.job_sse_heartbeat_sec:
                yield ": heartbeat\n\n"
                last_hb = now
            if now - t_start >= settings.job_sse_max_duration_sec:
                yield f"event: timeout\ndata: {json.dumps({'last_seq': cursor})}\n\n"
                break
            await asyncio.sleep(settings.job_sse_poll_sec)

    return StreamingResponse(_gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.get("/{job_id}/logs")
def download_job_logs(
    job_id: str,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> Response:
    jid = validate_safe_id(job_id, "job_id")
    job = JobRepository(db).get_job(owner_id, jid)
    if job is None:
        raise APIError(404, "job_not_found", f"Job '{jid}' not found.")
    if not job.log_relpath:
        return Response(content="", media_type="application/x-ndjson")
    p = request.app.state.storage.resolve_safe(job.log_relpath)
    if not p.exists():
        return Response(content="", media_type="application/x-ndjson")
    return Response(
        content=p.read_text(encoding="utf-8"),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{jid}.jsonl"'},
    )


@router.post("/{job_id}/cancel", response_model=JobActionResponse)
def cancel_job(
    job_id: str,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> JobActionResponse:
    job = JobRepository(db).request_cancel(owner_id, validate_safe_id(job_id, "job_id"))
    return JobActionResponse(job_id=job.id, action="cancel", status=job.status, message="Cancellation recorded.")


@router.post("/{job_id}/pause", response_model=JobActionResponse)
def pause_job(
    job_id: str,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> JobActionResponse:
    job = JobRepository(db).request_pause(owner_id, validate_safe_id(job_id, "job_id"))
    return JobActionResponse(job_id=job.id, action="pause", status=job.status, message="Pause recorded.")


@router.post("/{job_id}/resume", response_model=JobActionResponse)
def resume_job(
    job_id: str,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> JobActionResponse:
    job = JobRepository(db).resume_job(owner_id, validate_safe_id(job_id, "job_id"))
    return JobActionResponse(job_id=job.id, action="resume", status=job.status, message="Job resumed and re-queued.")


@router.post("/{job_id}/retry", response_model=JobActionResponse)
def retry_job(
    job_id: str,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> JobActionResponse:
    job = JobRepository(db).retry_job(owner_id, validate_safe_id(job_id, "job_id"))
    return JobActionResponse(job_id=job.id, action="retry", status=job.status, message="Job retry queued.")


@router.get("/{job_id}/result")
def get_job_result(
    job_id: str,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    jid = validate_safe_id(job_id, "job_id")
    job = JobRepository(db).get_job(owner_id, jid)
    if job is None:
        raise APIError(404, "job_not_found", f"Job '{jid}' not found.")
    rec = ExperimentRepository(db).get_result_by_job(owner_id, jid)
    if rec is None:
        raise APIError(409, "result_not_ready", f"Result not ready (job status: {job.status}).")
    if rec.artifact_relpath and rec.artifact_sha256:
        if not request.app.state.storage.verify_sha256(rec.artifact_relpath, rec.artifact_sha256):
            raise APIError(409, "artifact_integrity_error", "Result artifact SHA-256 verification failed.")
    return {
        "result_id": rec.id,
        "job_id": rec.job_id,
        "result_type": rec.result_type,
        "dataset_id": rec.dataset_id,
        "dataset_version": rec.dataset_version,
        "artifact_sha256": rec.artifact_sha256,
        "summary": rec.summary_json,
    }
