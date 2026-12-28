"""Phase 7D: Persistent background job dispatcher (atomic lock, resource admission, periodic recovery).

Launches isolated subprocess workers so FastAPI's asyncio event loop NEVER blocks.
Passes DB URL and worker token via environment variables (NOT CLI argv).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from typing import Any

from sqlalchemy import Engine

from optidemand.api.db.base import as_utc, utc_now
from optidemand.api.db.session import create_session_factory
from optidemand.api.repositories.jobs import JobRepository
from optidemand.api.services.storage import IsolatedStorage
from optidemand.api.settings import APISettings
from optidemand.utils.resources import check_worker_admission

logger = logging.getLogger("optidemand.api.jobs")


class JobDispatcher:
    """Lightweight daemon thread supervising isolated subprocess job workers."""

    def __init__(self, engine: Engine, settings: APISettings, storage: IsolatedStorage) -> None:
        self.engine = engine
        self.settings = settings
        self.storage = storage
        self._session_factory = create_session_factory(engine)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._active: dict[str, tuple[subprocess.Popen[bytes], str, float]] = {}
        self._lock = threading.Lock()
        self._lockfile_path = storage.base_dir / ".dispatcher.lock"
        self._owns_lock = False
        self._last_recovery_ts = 0.0

    def _acquire_sqlite_lock(self) -> bool:
        """Atomically acquire single-dispatcher lockfile using O_CREAT | O_EXCL."""
        if not self.settings.is_sqlite:
            return True
        for _ in range(2):
            try:
                fd = os.open(str(self._lockfile_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, f"{os.getpid()}".encode())
                finally:
                    os.close(fd)
                self._owns_lock = True
                return True
            except FileExistsError:
                try:
                    old_pid = int(self._lockfile_path.read_text(encoding="utf-8").strip())
                    import psutil
                    if old_pid == os.getpid() or psutil.pid_exists(old_pid):
                        logger.warning("Dispatcher lock %s already held (pid=%d); skipping start.", self._lockfile_path, old_pid)
                        return False
                    # Stale lock from dead PID — remove and retry atomic create once
                    self._lockfile_path.unlink(missing_ok=True)
                except (ValueError, OSError):
                    return False
        return False

    def _release_sqlite_lock(self) -> None:
        if self._owns_lock and self._lockfile_path.exists():
            try:
                self._lockfile_path.unlink()
            except OSError:
                pass
            self._owns_lock = False

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run_lease_recovery(self) -> int:
        db = self._session_factory()
        try:
            repo = JobRepository(db)
            rec = repo.recover_expired_jobs(verify_checkpoint_fn=self.storage.verify_sha256)
            if rec:
                logger.info("Recovered %d expired-lease job(s).", rec)
            return rec
        except Exception as exc:
            db.rollback()
            logger.exception("Lease recovery error: %s", exc)
            return 0
        finally:
            db.close()

    def start(self) -> None:
        if not self.settings.enable_dispatcher or self.is_running:
            return
        if not self._acquire_sqlite_lock():
            return
        self._run_lease_recovery()
        self._last_recovery_ts = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="optidemand-job-dispatcher", daemon=True)
        self._thread.start()

    def stop(self, timeout_sec: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_sec)
        with self._lock:
            items = list(self._active.items())
            self._active.clear()
        for _, (proc, _tok, _ts) in items:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=self.settings.job_cancel_grace_sec)
                except subprocess.TimeoutExpired:
                    proc.kill()
                except OSError:
                    pass
        self._release_sqlite_lock()

    def _reap_finished(self) -> None:
        with self._lock:
            finished_ids = [jid for jid, (proc, _tok, _ts) in self._active.items() if proc.poll() is not None]
            reaped = [(jid, self._active.pop(jid)) for jid in finished_ids]

        if not reaped:
            return

        db = self._session_factory()
        try:
            repo = JobRepository(db)
            for jid, (proc, tok, t_start) in reaped:
                rc = proc.returncode
                job = repo.get_job_any(jid)
                if job is not None and job.status == "running" and job.worker_token == tok:
                    if job.cancel_requested:
                        repo.mark_fenced_terminal(
                            jid,
                            tok,
                            status="cancelled",
                            stage="cancelled",
                            progress_pct=float(job.progress_pct or 0.0),
                            elapsed_sec=round(time.monotonic() - t_start, 2),
                            message="Job cancelled (worker terminated).",
                        )
                    elif job.pause_requested:
                        repo.mark_fenced_terminal(
                            jid,
                            tok,
                            status="paused",
                            stage="paused",
                            progress_pct=float(job.progress_pct or 0.0),
                            elapsed_sec=round(time.monotonic() - t_start, 2),
                            message="Job paused (worker exited).",
                        )
                    else:
                        msg = f"Worker process exited unexpectedly (code {rc})."
                        repo.mark_fenced_terminal(
                            jid,
                            tok,
                            status="failed",
                            stage="failed",
                            progress_pct=float(job.progress_pct or 0.0),
                            elapsed_sec=round(time.monotonic() - t_start, 2),
                            message=msg,
                            error_message=msg,
                        )
        finally:
            db.close()

    def _enforce_cancel_timeouts(self) -> None:
        with self._lock:
            active_copy = list(self._active.items())
        if not active_copy:
            return
        db = self._session_factory()
        try:
            repo = JobRepository(db)
            for jid, (proc, _tok, _ts) in active_copy:
                if proc.poll() is not None:
                    continue
                job = repo.get_job_any(jid)
                if job is not None and job.cancel_requested:
                    upd = as_utc(job.updated_at)
                    if upd and (utc_now() - upd).total_seconds() > self.settings.job_cancel_grace_sec:
                        logger.warning("Force-terminating unresponsive cancelled worker pid=%s for job %s", proc.pid, jid)
                        try:
                            proc.terminate()
                        except OSError:
                            pass
        finally:
            db.close()

    def _dispatch_one_if_room(self) -> None:
        with self._lock:
            if len(self._active) >= self.settings.max_concurrent_jobs:
                return

        adm = check_worker_admission(
            self.settings.storage_dir,
            estimated_worker_rss_gb=self.settings.job_default_worker_rss_gb,
            os_headroom_gb=self.settings.job_os_headroom_gb,
            min_free_disk_gb=self.settings.job_min_free_disk_gb,
        )
        db = self._session_factory()
        try:
            repo = JobRepository(db)
            if not adm.admitted:
                # Check admission BEFORE claiming so attempts are NOT consumed (Review 016 M4)!
                repo.mark_next_queued_waiting_resources(adm.reason, adm.to_dict())
                return

            claimed = repo.claim_next_queued_job(lease_sec=self.settings.job_lease_sec)
            if claimed is None:
                return
            job, tok = claimed
            cmd = [
                sys.executable,
                "-m",
                "optidemand.api.services.worker",
                "--job-id",
                job.id,
                "--storage-dir",
                str(self.settings.storage_dir),
                "--lease-sec",
                str(self.settings.job_lease_sec),
            ]
            # Secrets/tokens passed via env vars, NOT CLI argv (Review 016 H8)
            child_env = {
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                "OPTIDEMAND_ENVIRONMENT": self.settings.environment,
                "OPTIDEMAND_WORKER_DB_URL": self.settings.database_url,
                "OPTIDEMAND_WORKER_TOKEN": tok,
            }
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=child_env,
                )
            except Exception as spawn_exc:
                logger.exception("Failed to spawn worker for job %s: %s", job.id, spawn_exc)
                repo.mark_fenced_terminal(
                    job.id,
                    tok,
                    status="failed",
                    stage="failed",
                    progress_pct=0.0,
                    elapsed_sec=0.0,
                    message="Failed to launch worker process.",
                    error_message="Failed to launch worker process.",
                )
                return

            job.worker_pid = int(proc.pid)
            db.commit()
            with self._lock:
                self._active[job.id] = (proc, tok, time.monotonic())
            logger.info("Dispatched job %s (%s) in subprocess pid=%d", job.id, job.job_type, proc.pid)
        except Exception as exc:
            db.rollback()
            logger.exception("Dispatcher failed to launch worker: %s", exc)
        finally:
            db.close()

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._reap_finished()
                self._enforce_cancel_timeouts()
                if time.monotonic() - self._last_recovery_ts >= max(5.0, self.settings.job_lease_sec / 4.0):
                    self._run_lease_recovery()
                    self._last_recovery_ts = time.monotonic()
                self._dispatch_one_if_room()
            except Exception as exc:
                logger.exception("Dispatcher loop error: %s", exc)
            self._stop.wait(self.settings.job_poll_interval_sec)

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "running": self.is_running,
            "active_workers": self.active_count(),
            "max_concurrent_jobs": self.settings.max_concurrent_jobs,
        }
