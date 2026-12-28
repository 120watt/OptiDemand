"""Persistent job repository with atomic idempotency, conditional claiming, and worker fencing."""

from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from optidemand.api.db.base import as_utc, utc_now
from optidemand.api.db.models import (
    TERMINAL_JOB_STATUSES,
    Experiment,
    Job,
    JobEvent,
    ModelArtifact,
    ResultRecord,
)
from optidemand.api.db.session import run_with_sqlite_retry
from optidemand.api.errors import APIError
from optidemand.api.repositories.experiments import canonical_hash


def compute_job_request_hash(
    job_type: str,
    dataset_id: str | None,
    dataset_version: int | None,
    payload: dict[str, Any],
    max_attempts: int = 2,
) -> str:
    return canonical_hash({
        "job_type": job_type,
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "payload": payload,
        "max_attempts": int(max_attempts),
    })


class JobRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def submit_job(
        self,
        *,
        owner_id: str,
        job_type: str,
        dataset_id: str | None,
        dataset_version: int | None,
        payload: dict[str, Any],
        idempotency_key: str | None = None,
        max_attempts: int = 2,
    ) -> tuple[Job, bool]:
        """Atomically insert a job enforcing (owner_id, idempotency_key) + request_hash.

        Returns ``(job, created)``. Raises 409 Conflict if idempotency_key is reused with a
        different payload hash.
        """
        req_hash = compute_job_request_hash(job_type, dataset_id, dataset_version, payload, max_attempts=max_attempts)

        if idempotency_key:
            existing = self.db.execute(
                select(Job).where(Job.owner_id == owner_id, Job.idempotency_key == idempotency_key)
            ).scalar_one_or_none()
            if existing is not None:
                if existing.request_hash != req_hash:
                    raise APIError(
                        409,
                        "idempotency_conflict",
                        "Idempotency key was already used with a different job payload.",
                    )
                return existing, False

        job_id = f"job_{uuid.uuid4().hex[:20]}"
        now = utc_now()
        job = Job(
            id=job_id,
            owner_id=owner_id,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            job_type=job_type,
            idempotency_key=idempotency_key,
            request_hash=req_hash,
            status="queued",
            stage="queued",
            progress_pct=0.0,
            elapsed_sec=0.0,
            payload_json=payload,
            max_attempts=max_attempts,
            created_at=now,
            updated_at=now,
        )

        def _insert() -> Job:
            self.db.add(job)
            self.db.flush()
            self._append_event_tx(job_id, "queued", "queued", 0.0, f"Job {job_type} queued.", None)
            self.db.commit()
            self.db.refresh(job)
            return job

        try:
            return run_with_sqlite_retry(_insert, session=self.db), True
        except IntegrityError as exc:
            self.db.rollback()
            if idempotency_key:
                existing = self.db.execute(
                    select(Job).where(Job.owner_id == owner_id, Job.idempotency_key == idempotency_key)
                ).scalar_one_or_none()
                if existing is not None:
                    if existing.request_hash != req_hash:
                        raise APIError(
                            409,
                            "idempotency_conflict",
                            "Idempotency key was already used with a different job payload.",
                        ) from exc
                    return existing, False
            raise

    def _append_event_tx(
        self,
        job_id: str,
        status: str,
        stage: str,
        progress_pct: float,
        message: str,
        telemetry: dict[str, Any] | None,
    ) -> int:
        # Allocate seq strictly inside nested savepoint so concurrent event writers retry cleanly
        for attempt in range(5):
            max_seq = int(
                self.db.execute(select(func.coalesce(func.max(JobEvent.seq), 0)).where(JobEvent.job_id == job_id)).scalar_one()
            )
            seq = max_seq + 1
            try:
                with self.db.begin_nested():
                    self.db.add(
                        JobEvent(
                            job_id=job_id,
                            seq=seq,
                            status=status,
                            stage=stage,
                            progress_pct=max(0.0, min(100.0, float(progress_pct))),
                            message=message,
                            telemetry_json=telemetry,
                            created_at=utc_now(),
                        )
                    )
                    self.db.flush()
                return seq
            except IntegrityError:
                if attempt == 4:
                    raise
                continue
        raise RuntimeError("Unreachable event sequence loop.")

    def append_event(
        self,
        job_id: str,
        status: str,
        stage: str,
        progress_pct: float,
        message: str,
        telemetry: dict[str, Any] | None = None,
    ) -> None:
        def _do() -> None:
            self._append_event_tx(job_id, status, stage, progress_pct, message, telemetry)
            self.db.commit()

        run_with_sqlite_retry(_do)

    def get_job(self, owner_id: str, job_id: str) -> Job | None:
        return self.db.execute(
            select(Job).where(Job.owner_id == owner_id, Job.id == job_id)
        ).scalar_one_or_none()

    def get_job_any(self, job_id: str) -> Job | None:
        return self.db.execute(select(Job).where(Job.id == job_id)).scalar_one_or_none()

    def get_result_id(self, job_id: str) -> str | None:
        return self.db.execute(select(ResultRecord.id).where(ResultRecord.job_id == job_id)).scalar_one_or_none()

    def list_jobs(
        self,
        owner_id: str,
        status: str | None = None,
        dataset_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Job], int]:
        conds = [Job.owner_id == owner_id]
        if status:
            conds.append(Job.status == status)
        if dataset_id:
            conds.append(Job.dataset_id == dataset_id)
        total = int(self.db.execute(select(func.count()).select_from(Job).where(*conds)).scalar_one())
        rows = list(
            self.db.execute(
                select(Job).where(*conds).order_by(Job.created_at.desc()).offset(offset).limit(limit)
            ).scalars()
        )
        return rows, total

    def list_events(self, job_id: str, after_seq: int = 0, limit: int = 200) -> list[JobEvent]:
        return list(
            self.db.execute(
                select(JobEvent)
                .where(JobEvent.job_id == job_id, JobEvent.seq > after_seq)
                .order_by(JobEvent.seq.asc())
                .limit(limit)
            ).scalars()
        )

    def claim_next_queued_job(self, lease_sec: int = 120) -> tuple[Job, str] | None:
        """Atomically claim one queued/waiting job with a unique worker_token and lease."""
        def _do() -> tuple[Job, str] | None:
            cand = self.db.execute(
                select(Job.id)
                .where(Job.status.in_(("queued", "waiting_resources")), Job.cancel_requested.is_(False), Job.pause_requested.is_(False))
                .order_by(Job.created_at.asc())
                .limit(1)
            ).scalar_one_or_none()
            if cand is None:
                return None
            tok = uuid.uuid4().hex
            now = utc_now()
            exp = now + timedelta(seconds=lease_sec)
            res = self.db.execute(
                update(Job)
                .where(
                    Job.id == cand,
                    Job.status.in_(("queued", "waiting_resources")),
                    Job.cancel_requested.is_(False),
                    Job.pause_requested.is_(False),
                )
                .values(
                    status="running",
                    stage="starting",
                    worker_token=tok,
                    heartbeat_at=now,
                    lease_expires_at=exp,
                    attempt_count=Job.attempt_count + 1,
                    started_at=func.coalesce(Job.started_at, now),
                    updated_at=now,
                )
            )
            if res.rowcount != 1:
                self.db.rollback()
                return None
            self._append_event_tx(cand, "running", "starting", 1.0, "Worker claimed job.", None)
            self.db.commit()
            job = self.db.execute(select(Job).where(Job.id == cand)).scalar_one()
            return job, tok

        return run_with_sqlite_retry(_do)

    def update_fenced_progress(
        self,
        job_id: str,
        worker_token: str,
        *,
        stage: str,
        progress_pct: float,
        elapsed_sec: float,
        eta_sec: float | None = None,
        telemetry: dict[str, Any] | None = None,
        checkpoint_relpath: str | None = None,
        checkpoint_sha256: str | None = None,
        checkpoint_schema_version: str | None = None,
        lease_sec: int = 120,
        log_event_message: str | None = None,
    ) -> bool:
        """Update running job strictly if worker_token still owns the lease."""
        def _do() -> bool:
            now = utc_now()
            vals: dict[str, Any] = {
                "stage": stage,
                "progress_pct": max(0.0, min(100.0, float(progress_pct))),
                "elapsed_sec": float(elapsed_sec),
                "eta_sec": float(eta_sec) if eta_sec is not None else None,
                "heartbeat_at": now,
                "lease_expires_at": now + timedelta(seconds=lease_sec),
                "updated_at": now,
            }
            if telemetry is not None:
                vals["telemetry_json"] = telemetry
            if checkpoint_relpath is not None:
                vals["checkpoint_relpath"] = checkpoint_relpath
                vals["checkpoint_sha256"] = checkpoint_sha256
                vals["checkpoint_schema_version"] = checkpoint_schema_version
            res = self.db.execute(
                update(Job)
                .where(Job.id == job_id, Job.worker_token == worker_token, Job.status == "running")
                .values(**vals)
            )
            if res.rowcount != 1:
                self.db.rollback()
                return False
            if log_event_message:
                self._append_event_tx(job_id, "running", stage, float(progress_pct), log_event_message, telemetry)
            self.db.commit()
            return True

        return run_with_sqlite_retry(_do)

    def mark_fenced_terminal(
        self,
        job_id: str,
        worker_token: str,
        *,
        status: str,
        stage: str,
        progress_pct: float,
        elapsed_sec: float,
        message: str,
        error_message: str | None = None,
        telemetry: dict[str, Any] | None = None,
        experiment_id: str | None = None,
    ) -> bool:
        def _do() -> bool:
            now = utc_now()
            vals: dict[str, Any] = {
                "status": status,
                "stage": stage,
                "progress_pct": max(0.0, min(100.0, float(progress_pct))),
                "elapsed_sec": float(elapsed_sec),
                "eta_sec": 0.0 if status == "completed" else None,
                "error_message": error_message,
                "worker_pid": None,
                "worker_token": None,
                "lease_expires_at": None,
                "finished_at": now if status in TERMINAL_JOB_STATUSES else None,
                "updated_at": now,
            }
            if telemetry is not None:
                vals["telemetry_json"] = telemetry
            if experiment_id is not None:
                vals["experiment_id"] = experiment_id
            res = self.db.execute(
                update(Job)
                .where(Job.id == job_id, Job.worker_token == worker_token)
                .values(**vals)
            )
            if res.rowcount != 1:
                self.db.rollback()
                return False
            self._append_event_tx(job_id, status, stage, float(progress_pct), message, telemetry)
            self.db.commit()
            return True

        return run_with_sqlite_retry(_do)

    def set_waiting_resources(self, job_id: str, worker_token: str, message: str, telemetry: dict[str, Any]) -> bool:
        def _do() -> bool:
            now = utc_now()
            res = self.db.execute(
                update(Job)
                .where(Job.id == job_id, Job.worker_token == worker_token, Job.status == "running")
                .values(
                    status="waiting_resources",
                    stage="waiting_resources",
                    error_message=message,
                    telemetry_json=telemetry,
                    worker_token=None,
                    worker_pid=None,
                    lease_expires_at=None,
                    updated_at=now,
                )
            )
            if res.rowcount != 1:
                self.db.rollback()
                return False
            self._append_event_tx(job_id, "waiting_resources", "waiting_resources", 0.0, message, telemetry)
            self.db.commit()
            return True

        return run_with_sqlite_retry(_do)

    def request_cancel(self, owner_id: str, job_id: str) -> Job:
        def _do() -> Job:
            job = self.get_job(owner_id, job_id)
            if job is None:
                raise APIError(404, "job_not_found", f"Job {job_id} not found.")
            if job.status in TERMINAL_JOB_STATUSES:
                raise APIError(409, "job_terminal", f"Job {job_id} is already {job.status}.")
            now = utc_now()
            job.cancel_requested = True
            if job.status in ("queued", "waiting_resources", "paused"):
                job.status = "cancelled"
                job.stage = "cancelled"
                job.worker_token = None
                job.worker_pid = None
                job.lease_expires_at = None
                job.finished_at = now
                self._append_event_tx(job_id, "cancelled", "cancelled", job.progress_pct, "Job cancelled before completion.", None)
            else:
                self._append_event_tx(job_id, job.status, job.stage, job.progress_pct, "Cancellation requested.", None)
            job.updated_at = now
            self.db.commit()
            self.db.refresh(job)
            return job

        return run_with_sqlite_retry(_do)

    def request_pause(self, owner_id: str, job_id: str) -> Job:
        def _do() -> Job:
            job = self.get_job(owner_id, job_id)
            if job is None:
                raise APIError(404, "job_not_found", f"Job {job_id} not found.")
            if job.status in TERMINAL_JOB_STATUSES:
                raise APIError(409, "job_terminal", f"Job {job_id} is already {job.status}.")
            if job.status == "paused":
                return job
            now = utc_now()
            job.pause_requested = True
            if job.status in ("queued", "waiting_resources"):
                job.status = "paused"
                job.stage = "paused"
                job.worker_token = None
                job.lease_expires_at = None
                self._append_event_tx(job_id, "paused", "paused", job.progress_pct, "Job paused before start.", None)
            else:
                self._append_event_tx(job_id, job.status, job.stage, job.progress_pct, "Pause requested at next checkpoint.", None)
            job.updated_at = now
            self.db.commit()
            self.db.refresh(job)
            return job

        return run_with_sqlite_retry(_do)

    def resume_job(self, owner_id: str, job_id: str) -> Job:
        def _do() -> Job:
            job = self.get_job(owner_id, job_id)
            if job is None:
                raise APIError(404, "job_not_found", f"Job {job_id} not found.")
            if job.status not in ("paused", "waiting_resources"):
                raise APIError(409, "invalid_transition", f"Cannot resume job in status '{job.status}'.")
            now = utc_now()
            job.status = "queued"
            job.stage = "queued"
            job.pause_requested = False
            job.cancel_requested = False
            job.error_message = None
            job.updated_at = now
            self._append_event_tx(job_id, "queued", "queued", job.progress_pct, "Job resumed and re-queued.", None)
            self.db.commit()
            self.db.refresh(job)
            return job

        return run_with_sqlite_retry(_do)

    def retry_job(self, owner_id: str, job_id: str) -> Job:
        def _do() -> Job:
            job = self.get_job(owner_id, job_id)
            if job is None:
                raise APIError(404, "job_not_found", f"Job {job_id} not found.")
            if job.status not in ("failed", "cancelled"):
                raise APIError(409, "invalid_transition", f"Cannot retry job in status '{job.status}'.")
            if job.attempt_count >= job.max_attempts:
                raise APIError(409, "max_attempts_reached", f"Job {job_id} reached max_attempts={job.max_attempts}.")
            now = utc_now()
            job.status = "queued"
            job.stage = "queued"
            job.progress_pct = 0.0
            job.error_message = None
            job.pause_requested = False
            job.cancel_requested = False
            job.worker_token = None
            job.worker_pid = None
            job.lease_expires_at = None
            job.finished_at = None
            job.updated_at = now
            self._append_event_tx(job_id, "queued", "queued", 0.0, f"Retry queued (previous attempts: {job.attempt_count}).", None)
            self.db.commit()
            self.db.refresh(job)
            return job

        return run_with_sqlite_retry(_do)

    def mark_next_queued_waiting_resources(self, message: str, telemetry: dict[str, Any]) -> bool:
        """Mark earliest queued job as waiting_resources WITHOUT consuming an attempt."""
        def _do() -> bool:
            cand = self.db.execute(
                select(Job.id)
                .where(Job.status == "queued", Job.cancel_requested.is_(False), Job.pause_requested.is_(False))
                .order_by(Job.created_at.asc())
                .limit(1)
            ).scalar_one_or_none()
            if cand is None:
                return False
            now = utc_now()
            res = self.db.execute(
                update(Job)
                .where(Job.id == cand, Job.status == "queued", Job.cancel_requested.is_(False), Job.pause_requested.is_(False))
                .values(status="waiting_resources", stage="waiting_resources", error_message=message, telemetry_json=telemetry, updated_at=now)
            )
            if res.rowcount != 1:
                self.db.rollback()
                return False
            self._append_event_tx(cand, "waiting_resources", "waiting_resources", 0.0, message, telemetry)
            self.db.commit()
            return True

        return run_with_sqlite_retry(_do, session=self.db)

    def renew_lease(self, job_id: str, worker_token: str, lease_sec: int = 120) -> bool:
        def _do() -> bool:
            now = utc_now()
            res = self.db.execute(
                update(Job)
                .where(Job.id == job_id, Job.worker_token == worker_token, Job.status == "running")
                .values(heartbeat_at=now, lease_expires_at=now + timedelta(seconds=lease_sec), updated_at=now)
            )
            self.db.commit()
            return res.rowcount == 1

        return run_with_sqlite_retry(_do, session=self.db)

    def set_fenced_log_relpath(self, job_id: str, worker_token: str, log_relpath: str) -> bool:
        """Atomically attach attempt-scoped log path ONLY while worker owns the running lease."""
        def _do() -> bool:
            now = utc_now()
            res = self.db.execute(
                update(Job)
                .where(Job.id == job_id, Job.worker_token == worker_token, Job.status == "running")
                .values(log_relpath=log_relpath, updated_at=now)
            )
            self.db.commit()
            return res.rowcount == 1

        return run_with_sqlite_retry(_do, session=self.db)

    def publish_fenced_result_and_complete(
        self,
        *,
        job_id: str,
        worker_token: str,
        result_id: str,
        owner_id: str,
        dataset_id: str | None,
        dataset_version: int | None,
        experiment_id: str | None,
        result_type: str,
        summary_json: dict[str, Any],
        artifact_relpath: str,
        artifact_sha256: str,
        elapsed_sec: float,
        message: str,
        telemetry: dict[str, Any],
        experiment_record: dict[str, Any] | None = None,
        model_records: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Atomically publish Experiment, ModelArtifacts, ResultRecord AND complete Job ONLY if fenced."""
        def _do() -> bool:
            now = utc_now()
            # Insert Experiment BEFORE updating jobs.experiment_id FK; if fencing fails, rollback removes it atomically!
            if experiment_record is not None:
                self.db.add(Experiment(**experiment_record))
                self.db.flush()
            res = self.db.execute(
                update(Job)
                .where(
                    Job.id == job_id,
                    Job.worker_token == worker_token,
                    Job.status == "running",
                    Job.cancel_requested.is_(False),
                    Job.pause_requested.is_(False),
                )
                .values(
                    status="completed",
                    stage="completed",
                    progress_pct=100.0,
                    elapsed_sec=float(elapsed_sec),
                    eta_sec=0.0,
                    error_message=None,
                    worker_pid=None,
                    worker_token=None,
                    lease_expires_at=None,
                    finished_at=now,
                    telemetry_json=telemetry,
                    experiment_id=experiment_id,
                    updated_at=now,
                )
            )
            if res.rowcount != 1:
                self.db.rollback()
                return False
            if model_records:
                for mr in model_records:
                    self.db.add(ModelArtifact(**mr))
                self.db.flush()
            self.db.add(
                ResultRecord(
                    id=result_id,
                    owner_id=owner_id,
                    dataset_id=dataset_id,
                    dataset_version=dataset_version,
                    experiment_id=experiment_id,
                    job_id=job_id,
                    result_type=result_type,
                    summary_json=summary_json,
                    artifact_relpath=artifact_relpath,
                    artifact_sha256=artifact_sha256,
                    created_at=now,
                )
            )
            self._append_event_tx(job_id, "completed", "completed", 100.0, message, telemetry)
            self.db.commit()
            return True

        return run_with_sqlite_retry(_do, session=self.db)

    def recover_expired_jobs(self, verify_checkpoint_fn=None) -> int:
        """Recover running jobs whose lease expired, re-checking expiry atomically in UPDATE WHERE."""
        now = utc_now()
        recovered = 0
        running = list(self.db.execute(select(Job).where(Job.status == "running")).scalars())
        for job in running:
            exp = as_utc(job.lease_expires_at)
            if exp is None or exp > now:
                continue
            has_valid_cp = False
            if verify_checkpoint_fn is not None and job.checkpoint_relpath and job.checkpoint_sha256:
                has_valid_cp = bool(verify_checkpoint_fn(job.checkpoint_relpath, job.checkpoint_sha256))
            new_status = "paused" if has_valid_cp else "failed"
            msg = (
                "Recovered after lease expiry; valid checkpoint preserved for resume."
                if has_valid_cp
                else "Marked failed after worker lease expired without a valid checkpoint."
            )
            old_tok = job.worker_token
            res = self.db.execute(
                update(Job)
                .where(
                    Job.id == job.id,
                    Job.status == "running",
                    Job.worker_token == old_tok,
                    Job.lease_expires_at <= now,
                )
                .values(
                    status=new_status,
                    stage=new_status,
                    error_message=msg,
                    worker_token=None,
                    worker_pid=None,
                    lease_expires_at=None,
                    finished_at=now if new_status == "failed" else None,
                    updated_at=now,
                )
            )
            if res.rowcount == 1:
                self._append_event_tx(job.id, new_status, new_status, job.progress_pct, msg, None)
                recovered += 1
        if recovered:
            self.db.commit()
        return recovered
