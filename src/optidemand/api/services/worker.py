"""Phase 7D: Isolated subprocess worker with heartbeat thread, attempt-isolated paths, and fenced publication.

Security & robustness rules (Review 016 B3/H2/H6/H8/M5/M9):
  - DB URL & worker token read from environment variables (never CLI argv).
  - Independent daemon heartbeat thread renews lease continuously during long ML/MILP work.
  - Every artifact writes to an attempt-specific folder (`attempt_<tok[:12]>/`); result publication
    and job completion execute inside ONE fenced conditional transaction (`worker_token == tok`).
  - `_debug_step_sleep_sec` is honored ONLY when `OPTIDEMAND_ENVIRONMENT == "test"`.
  - Public error messages and logs redact internal stack traces / file paths.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from optidemand.api.db.base import utc_now
from optidemand.api.db.session import create_db_engine, create_session_factory
from optidemand.api.repositories.datasets import DatasetRepository
from optidemand.api.repositories.experiments import (
    ExperimentRepository,
    canonical_hash,
    resolve_published_models_dir,
    to_json_safe,
)
from optidemand.api.repositories.jobs import JobRepository
from optidemand.api.schemas.datasets import FeatureBuildRequest
from optidemand.api.schemas.forecasting import TrainRequest
from optidemand.api.schemas.inventory import (
    CustomMonteCarloRequest,
    CustomOptimizeRequest,
    CustomSimulateRequest,
)
from optidemand.api.schemas.jobs import FullWorkflowRequest
from optidemand.api.services.analytics import build_custom_features
from optidemand.api.services.forecasting import train_and_evaluate_custom_models
from optidemand.api.services.inventory import (
    run_custom_monte_carlo,
    run_custom_optimization,
    simulate_custom_inventory,
)
from optidemand.api.services.storage import IsolatedStorage
from optidemand.evaluation.registry import current_git_commit
from optidemand.utils.resources import ResourceMonitor, take_system_snapshot

CHECKPOINT_SCHEMA_VERSION = "1.0"
_LOG = logging.getLogger("optidemand.api.worker")


def _append_log(log_path: Path, level: str, stage: str, msg: str, extra: dict[str, Any] | None = None) -> None:
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "level": level,
            "stage": stage,
            "message": msg,
            "extra": extra or {},
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
    except OSError:
        pass


def _check_control(repo: JobRepository, job_id: str) -> tuple[bool, bool]:
    repo.db.expire_all()
    job = repo.get_job_any(job_id)
    if job is None:
        return True, False
    return bool(job.cancel_requested), bool(job.pause_requested)


def _telemetry_snapshot(mon: ResourceMonitor, storage_dir: Path) -> dict[str, Any]:
    sn = take_system_snapshot(storage_dir)
    return {
        "available_ram_gb": sn.available_ram_gb,
        "used_ram_percent": sn.used_ram_percent,
        "disk_free_gb": sn.disk_free_gb,
        "cpu_percent": sn.cpu_percent,
        "process_rss_mb": sn.process_rss_mb,
        "peak_rss_mb": round(mon._peak_rss_bytes / (1024**2), 2) if mon._peak_rss_bytes else sn.process_rss_mb,
    }


def _safe_public_error(exc: Exception) -> str:
    """Redact unexpected internals while keeping clear error type information."""
    if isinstance(exc, ValueError):
        return f"Invalid job input: {str(exc)[:200]}"
    if isinstance(exc, PermissionError):
        return "Permission denied while executing job."
    if isinstance(exc, FileNotFoundError):
        return "Required dataset or artifact file is missing."
    return f"Job execution failed ({type(exc).__name__})."


def _serialize_db_record(rec: dict[str, Any]) -> dict[str, Any]:
    out = dict(rec)
    ca = out.get("created_at")
    if isinstance(ca, datetime):
        out["created_at"] = ca.isoformat()
    return to_json_safe(out)


def _deserialize_db_record(rec: dict[str, Any]) -> dict[str, Any]:
    out = dict(rec)
    ca = out.get("created_at")
    if isinstance(ca, str):
        out["created_at"] = datetime.fromisoformat(ca)
    return out


def execute_job(
    *,
    job_id: str,
    worker_token: str,
    database_url: str,
    storage_dir: Path,
    lease_sec: int = 120,
    environment: str = "development",
) -> int:
    engine = create_db_engine(database_url)
    session_factory = create_session_factory(engine)
    db = session_factory()
    storage = IsolatedStorage(storage_dir)
    t0 = time.perf_counter()
    hb_stop = threading.Event()
    hb_thread: threading.Thread | None = None
    log_path: Path | None = None
    last_pct = 0.0

    def _heartbeat_loop() -> None:
        interval = max(1.0, min(lease_sec / 3.0, 5.0))
        while not hb_stop.wait(interval):
            hdb = session_factory()
            try:
                ok = JobRepository(hdb).renew_lease(job_id, worker_token, lease_sec=lease_sec)
                if not ok:
                    return  # Lost ownership; stop renewing immediately
            except Exception:
                hdb.rollback()
            finally:
                hdb.close()

    try:
        job_repo = JobRepository(db)
        ds_repo = DatasetRepository(db)
        exp_repo = ExperimentRepository(db)

        job = job_repo.get_job_any(job_id)
        if job is None or job.worker_token != worker_token:
            return 3

        owner_id = job.owner_id
        jdir = storage.job_dir(owner_id, job_id)
        attempt_dir = jdir / f"attempt_{worker_token[:12]}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        # Attempt-scoped log prevents stale workers from appending to a newer attempt's log (Review 018 L)
        log_path = attempt_dir / "job.jsonl"
        cp_path = attempt_dir / "checkpoint.json"
        if not job_repo.update_fenced_progress(
            job_id, worker_token, stage="initializing", progress_pct=1.0, elapsed_sec=0.0, lease_sec=lease_sec
        ):
            return 3
        if not job_repo.set_fenced_log_relpath(job_id, worker_token, storage.relpath(log_path)):
            return 3

        # Start independent heartbeat thread BEFORE heavy work (Review 016 H2)
        hb_thread = threading.Thread(target=_heartbeat_loop, name=f"hb-{job_id[:8]}", daemon=True)
        hb_thread.start()

        def _save_cp(step_name: str, completed_steps: list[str], state: dict[str, Any]) -> tuple[str, str]:
            sha = storage.write_json_atomic(
                cp_path,
                {
                    "schema_version": CHECKPOINT_SCHEMA_VERSION,
                    "job_id": job_id,
                    "step": step_name,
                    "completed_steps": completed_steps,
                    "state": to_json_safe(state),
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            return storage.relpath(cp_path), sha

        def _load_cp() -> tuple[list[str], dict[str, Any]]:
            if job.checkpoint_relpath and job.checkpoint_sha256:
                if storage.verify_sha256(job.checkpoint_relpath, job.checkpoint_sha256):
                    data = storage.read_json_verified(job.checkpoint_relpath, job.checkpoint_sha256)
                    if data.get("schema_version") == CHECKPOINT_SCHEMA_VERSION:
                        return list(data.get("completed_steps", [])), dict(data.get("state", {}))
            return [], {}

        completed_steps, cp_state = _load_cp()
        payload = dict(job.payload_json or {})
        job_type = job.job_type
        dataset_id = job.dataset_id
        dataset_version = job.dataset_version
        has_cp = bool(completed_steps)

        _append_log(log_path, "INFO", "worker_start", f"Started {job_type}", {"resumed_steps": completed_steps})

        with ResourceMonitor(f"api_job_{job_id}", sample_interval_sec=0.5, temp_dir=attempt_dir) as mon:
            def _progress(stage: str, pct: float, msg: str, eta: float | None = None, cp_info: tuple[str, str] | None = None) -> bool:
                nonlocal last_pct, has_cp
                last_pct = pct
                if cp_info is not None:
                    has_cp = True
                tel = _telemetry_snapshot(mon, storage.base_dir)
                _append_log(log_path, "INFO", stage, msg, {"progress_pct": pct, **tel})
                return job_repo.update_fenced_progress(
                    job_id,
                    worker_token,
                    stage=stage,
                    progress_pct=pct,
                    elapsed_sec=round(time.perf_counter() - t0, 2),
                    eta_sec=round(eta, 2) if eta is not None else None,
                    telemetry=tel,
                    checkpoint_relpath=cp_info[0] if cp_info else None,
                    checkpoint_sha256=cp_info[1] if cp_info else None,
                    checkpoint_schema_version=CHECKPOINT_SCHEMA_VERSION if cp_info else None,
                    lease_sec=lease_sec,
                    log_event_message=msg,
                )

            def _check_stop(stage: str, pct: float) -> int | None:
                cancel, pause = _check_control(job_repo, job_id)
                tel = _telemetry_snapshot(mon, storage.base_dir)
                if cancel:
                    _append_log(log_path, "WARN", "cancelled", f"Cancelled at stage {stage}.")
                    job_repo.mark_fenced_terminal(
                        job_id,
                        worker_token,
                        status="cancelled",
                        stage="cancelled",
                        progress_pct=pct,
                        elapsed_sec=round(time.perf_counter() - t0, 2),
                        message=f"Job cancelled cooperatively at stage {stage}.",
                        telemetry=tel,
                    )
                    return 0
                if pause:
                    pause_msg = (
                        f"Job paused cooperatively at stage {stage}; checkpoint saved."
                        if has_cp
                        else f"Job paused cooperatively at stage {stage} (before checkpoint; will restart on resume)."
                    )
                    _append_log(log_path, "INFO", "paused", pause_msg)
                    job_repo.mark_fenced_terminal(
                        job_id,
                        worker_token,
                        status="paused",
                        stage="paused",
                        progress_pct=pct,
                        elapsed_sec=round(time.perf_counter() - t0, 2),
                        message=pause_msg,
                        telemetry=tel,
                    )
                    return 0
                return None

            if not dataset_id:
                raise ValueError("dataset_id is required for this job type.")
            ver = ds_repo.get_version(owner_id, dataset_id, dataset_version)
            if ver is None:
                raise ValueError("Dataset version not found for owner.")
            vdir = storage.dataset_version_dir(owner_id, dataset_id, ver.version)
            parquet_path = storage.resolve_safe(ver.parquet_relpath)
            if not storage.verify_sha256(ver.parquet_relpath, ver.parquet_sha256):
                raise RuntimeError("Dataset integrity check failed.")
            has_price = bool((ver.validation_report_json or {}).get("optional_columns_present", {}).get("price", False))
            models_dir = vdir / "models"
            # Attempt-specific scratch dir avoids clobbering concurrent/recovered attempts (Review 016 B3)
            attempt_models_dir = attempt_dir / "models"

            # Debug sleep hook permitted strictly in test environment (Review 016 H6)
            step_sleep = (
                min(float(payload.get("_debug_step_sleep_sec", 0.0) or 0.0), 10.0)
                if environment.lower() == "test"
                else 0.0
            )
            clean_payload = {k: v for k, v in payload.items() if k != "_debug_step_sleep_sec"}

            def _maybe_sleep() -> None:
                if step_sleep > 0:
                    deadline = time.monotonic() + step_sleep
                    while time.monotonic() < deadline:
                        c, p = _check_control(job_repo, job_id)
                        if c or p:
                            return
                        time.sleep(0.1)

            def _build_fenced_model_records(artifacts: list[dict[str, Any]], exp_kind: str) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
                """Prepare immutable attempt-scoped Experiment & ModelArtifact rows (published ONLY via fenced commit!)."""
                now_utc = utc_now()
                exp_id_val = f"exp_{uuid.uuid4().hex[:20]}"
                exp_rec = {
                    "id": exp_id_val,
                    "owner_id": owner_id,
                    "dataset_id": dataset_id,
                    "dataset_version": ver.version,
                    "kind": exp_kind,
                    "config_json": payload,
                    "config_hash": canonical_hash(payload),
                    "git_commit": current_git_commit(),
                    "status": "completed",
                    "created_at": now_utc,
                }
                mdl_recs: list[dict[str, Any]] = []
                for art in artifacts:
                    src = Path(art["artifact_path"])
                    mdl_recs.append({
                        "id": f"mdl_{uuid.uuid4().hex[:20]}",
                        "owner_id": owner_id,
                        "experiment_id": exp_id_val,
                        "dataset_id": dataset_id,
                        "dataset_version": ver.version,
                        "model_name": art["model_name"],
                        "artifact_format": art["artifact_format"],
                        "artifact_relpath": storage.relpath(src),
                        "artifact_sha256": art["artifact_sha256"],
                        "metrics_json": art["metrics"],
                        "feature_cols_json": art["feature_cols"],
                        "train_rows": art["train_rows"],
                        "created_at": now_utc,
                    })
                return exp_id_val, exp_rec, mdl_recs

            exp_id: str | None = None
            pending_exp_rec: dict[str, Any] | None = None
            pending_model_recs: list[dict[str, Any]] = []
            summary: dict[str, Any] = {}
            res_type = job_type

            if job_type == "feature_build":
                if not _progress("building_features", 20.0, "Building strictly causal feature table...", eta=2.0):
                    return 3
                _maybe_sleep()
                rc = _check_stop("building_features", 20.0)
                if rc is not None:
                    return rc
                feat_cfg = FeatureBuildRequest.model_validate(clean_payload)
                feat_tmp = attempt_dir / "features.parquet"
                summary = build_custom_features(
                    parquet_path,
                    feat_tmp,
                    include_price_features=feat_cfg.include_price_features,
                    include_calendar_features=feat_cfg.include_calendar_features,
                    include_intermittency_features=feat_cfg.include_intermittency_features,
                )
                # Keep artifact strictly inside immutable attempt dir (never overwrite shared files pre-fence! — Review 017 B3)
                summary["artifact_relpath"] = storage.relpath(feat_tmp)
                summary["effective_config"] = feat_cfg.model_dump(mode="json", exclude={"run_async", "idempotency_key"})
                cp_info = _save_cp("features_done", ["features"], {"feature_rows": summary["feature_table_rows"]})
                if not _progress("saving_result", 90.0, "Persisting feature metadata...", eta=0.3, cp_info=cp_info):
                    return 3
                res_type = "features"

            elif job_type == "train_models":
                if not _progress("training_models", 15.0, "Training forecasting models on uploaded dataset...", eta=4.0):
                    return 3
                _maybe_sleep()
                rc = _check_stop("training_models", 15.0)
                if rc is not None:
                    return rc
                tr_cfg = TrainRequest.model_validate(clean_payload)
                out = train_and_evaluate_custom_models(
                    parquet_path,
                    attempt_models_dir,
                    requested_models=list(tr_cfg.models),
                    horizon_days=tr_cfg.horizon_days,
                    validation_days=tr_cfg.validation_days,
                    seed=tr_cfg.seed,
                    num_boost_round=tr_cfg.num_boost_round,
                )
                rc = _check_stop("saving_models", 85.0)
                if rc is not None:
                    return rc
                exp_id, pending_exp_rec, pending_model_recs = _build_fenced_model_records(out["artifacts"], "train_models")
                summary = {k: v for k, v in out.items() if k != "artifacts"}
                summary["effective_config"] = tr_cfg.model_dump(mode="json", exclude={"run_async", "idempotency_key"})
                cp_info = _save_cp("training_done", ["train"], {"experiment_id": exp_id, "best_model": out["best_model_by_rmse"]})
                if not _progress("saving_result", 90.0, "Prepared model artifacts for fenced publication.", eta=0.3, cp_info=cp_info):
                    return 3
                res_type = "model_training"

            elif job_type == "inventory_simulate":
                if not _progress("simulating_inventory", 25.0, "Running chronological inventory simulation...", eta=2.0):
                    return 3
                _maybe_sleep()
                rc = _check_stop("simulating_inventory", 25.0)
                if rc is not None:
                    return rc
                req_sim = CustomSimulateRequest.model_validate(clean_payload)
                pub_models_dir = resolve_published_models_dir(
                    storage, exp_repo, owner_id, dataset_id, ver.version, req_sim.model_name, models_dir
                )
                summary = simulate_custom_inventory(parquet_path, pub_models_dir, req_sim, has_price)
                res_type = "inventory_simulation"

            elif job_type == "monte_carlo":
                if not _progress("running_monte_carlo", 25.0, "Running CRN Monte Carlo risk simulation...", eta=3.0):
                    return 3
                _maybe_sleep()
                rc = _check_stop("running_monte_carlo", 25.0)
                if rc is not None:
                    return rc
                req_mc = CustomMonteCarloRequest.model_validate(clean_payload)
                pub_models_dir = resolve_published_models_dir(
                    storage, exp_repo, owner_id, dataset_id, ver.version, req_mc.model_name, models_dir
                )
                summary = run_custom_monte_carlo(parquet_path, pub_models_dir, req_mc, has_price)
                res_type = "monte_carlo"

            elif job_type == "optimize_budget":
                if not _progress("optimizing_budget", 25.0, "Solving budget-constrained HiGHS MILP...", eta=3.0):
                    return 3
                _maybe_sleep()
                rc = _check_stop("optimizing_budget", 25.0)
                if rc is not None:
                    return rc
                req_opt = CustomOptimizeRequest.model_validate(clean_payload)
                pub_models_dir = resolve_published_models_dir(
                    storage, exp_repo, owner_id, dataset_id, ver.version, req_opt.model_name, models_dir
                )
                summary = run_custom_optimization(parquet_path, pub_models_dir, req_opt, has_price)
                res_type = "budget_optimization"

            elif job_type == "full_workflow":
                wf_cfg = FullWorkflowRequest.model_validate(clean_payload)
                eff_eval_days = wf_cfg.effective_eval_days()
                eff_cfg_dump = wf_cfg.model_dump(mode="json")
                eff_cfg_dump["eval_days"] = eff_eval_days
                cp_state["effective_config"] = eff_cfg_dump
                total_stages = 5 if wf_cfg.include_monte_carlo else 4

                if "features" not in completed_steps:
                    if not _progress("features", 15.0, f"Stage 1/{total_stages}: Building causal features...", eta=6.0):
                        return 3
                    _maybe_sleep()
                    rc = _check_stop("features", 15.0)
                    if rc is not None:
                        return rc
                    feat_tmp = attempt_dir / "features.parquet"
                    feat_sum = build_custom_features(
                        parquet_path,
                        feat_tmp,
                        include_price_features=wf_cfg.include_price_features,
                        include_calendar_features=wf_cfg.include_calendar_features,
                        include_intermittency_features=wf_cfg.include_intermittency_features,
                    )
                    feat_sum["artifact_relpath"] = storage.relpath(feat_tmp)
                    completed_steps.append("features")
                    cp_state["features"] = feat_sum
                    cp_info = _save_cp("features", completed_steps, cp_state)
                    if not _progress("features_done", 25.0, f"Stage 1/{total_stages} complete (checkpoint saved).", eta=4.5, cp_info=cp_info):
                        return 3

                if "train" not in completed_steps:
                    if not _progress("training", 35.0, f"Stage 2/{total_stages}: Training forecasting models...", eta=4.0):
                        return 3
                    _maybe_sleep()
                    rc = _check_stop("training", 35.0)
                    if rc is not None:
                        return rc
                    out = train_and_evaluate_custom_models(
                        parquet_path,
                        attempt_models_dir,
                        requested_models=list(wf_cfg.models),
                        horizon_days=wf_cfg.horizon_days,
                        validation_days=wf_cfg.validation_days,
                        seed=wf_cfg.seed,
                        num_boost_round=wf_cfg.num_boost_round,
                    )
                    rc = _check_stop("training_promote", 50.0)
                    if rc is not None:
                        return rc
                    exp_id, pending_exp_rec, pending_model_recs = _build_fenced_model_records(out["artifacts"], "full_workflow")
                    completed_steps.append("train")
                    cp_state["train"] = {k: v for k, v in out.items() if k != "artifacts"}
                    cp_state["experiment_id"] = exp_id
                    # Store ONLY relative path & serialized pending DB rows for post-training resume (Review 018 BLOCKER/M)
                    cp_state["attempt_models_relpath"] = storage.relpath(attempt_models_dir)
                    cp_state["pending_experiment_record"] = _serialize_db_record(pending_exp_rec)
                    cp_state["pending_model_records"] = [_serialize_db_record(r) for r in pending_model_recs]
                    cp_info = _save_cp("train", completed_steps, cp_state)
                    if not _progress("training_done", 55.0, f"Stage 2/{total_stages} complete (checkpoint saved).", eta=2.5, cp_info=cp_info):
                        return 3
                else:
                    exp_id = cp_state.get("experiment_id")
                    raw_exp = cp_state.get("pending_experiment_record")
                    raw_mdls = cp_state.get("pending_model_records")
                    wf_rel = cp_state.get("attempt_models_relpath")
                    expected_trained = sum(
                        1
                        for r in (cp_state.get("train", {}).get("model_results") or [])
                        if isinstance(r, dict) and r.get("status") == "trained"
                    )
                    if (
                        not exp_id
                        or not isinstance(raw_exp, dict)
                        or raw_exp.get("id") != exp_id
                        or not isinstance(raw_mdls, list)
                        or not all(isinstance(r, dict) for r in raw_mdls)
                        or len(raw_mdls) != expected_trained
                        or not isinstance(wf_rel, str)
                        or not wf_rel.strip()
                    ):
                        raise RuntimeError("Resumed checkpoint is missing valid pending experiment, model, or artifact path metadata.")
                    pending_exp_rec = _deserialize_db_record(raw_exp)
                    pending_model_recs = [_deserialize_db_record(r) for r in raw_mdls]

                wf_rel_cur = cp_state.get("attempt_models_relpath")
                if not isinstance(wf_rel_cur, str) or not wf_rel_cur.strip():
                    raise RuntimeError("Missing attempt_models_relpath in workflow state.")
                wf_models_dir = storage.resolve_safe(wf_rel_cur)
                chosen_model = wf_cfg.model_name or cp_state["train"].get("best_model_by_rmse")

                if "simulate" not in completed_steps:
                    if not _progress("simulating", 65.0, f"Stage 3/{total_stages}: Simulating inventory policies...", eta=1.5):
                        return 3
                    _maybe_sleep()
                    rc = _check_stop("simulating", 65.0)
                    if rc is not None:
                        return rc
                    sim_req = CustomSimulateRequest(
                        version=ver.version,
                        model_name=chosen_model,
                        eval_days=eff_eval_days,
                        initial_days_of_supply=wf_cfg.initial_days_of_supply_sim,
                        strict_model=wf_cfg.strict_model,
                        params=wf_cfg.params,
                    )
                    cp_state["simulate"] = simulate_custom_inventory(parquet_path, wf_models_dir, sim_req, has_price)
                    completed_steps.append("simulate")
                    cp_info = _save_cp("simulate", completed_steps, cp_state)
                    if not _progress("simulating_done", 75.0, f"Stage 3/{total_stages} complete (checkpoint saved).", eta=1.0, cp_info=cp_info):
                        return 3

                if wf_cfg.include_monte_carlo and "monte_carlo" not in completed_steps:
                    if not _progress("monte_carlo", 80.0, f"Stage 4/{total_stages}: Running CRN Monte Carlo...", eta=1.0):
                        return 3
                    _maybe_sleep()
                    rc = _check_stop("monte_carlo", 80.0)
                    if rc is not None:
                        return rc
                    mc_req = CustomMonteCarloRequest(
                        version=ver.version,
                        model_name=chosen_model,
                        strict_model=wf_cfg.strict_model,
                        strict_horizon=wf_cfg.strict_horizon,
                        current_inventory=wf_cfg.mc_current_inventory,
                        n_paths=wf_cfg.mc_n_paths,
                        seed=wf_cfg.seed,
                        params=wf_cfg.params,
                    )
                    cp_state["monte_carlo"] = run_custom_monte_carlo(parquet_path, wf_models_dir, mc_req, has_price)
                    completed_steps.append("monte_carlo")
                    cp_info = _save_cp("monte_carlo", completed_steps, cp_state)
                    if not _progress("monte_carlo_done", 84.0, f"Stage 4/{total_stages} complete (checkpoint saved).", eta=0.7, cp_info=cp_info):
                        return 3

                if "optimize" not in completed_steps:
                    opt_stage = 5 if wf_cfg.include_monte_carlo else 4
                    if not _progress("optimizing", 87.0, f"Stage {opt_stage}/{total_stages}: Solving budget-constrained MILP...", eta=0.8):
                        return 3
                    _maybe_sleep()
                    rc = _check_stop("optimizing", 87.0)
                    if rc is not None:
                        return rc
                    opt_req = CustomOptimizeRequest(
                        version=ver.version,
                        model_name=chosen_model,
                        budget=wf_cfg.budget,
                        min_fill_rate_pct=wf_cfg.min_fill_rate_pct,
                        total_capacity=wf_cfg.total_capacity,
                        max_skus=wf_cfg.max_skus,
                        initial_days_of_supply=wf_cfg.initial_days_of_supply_opt,
                        time_limit_sec=wf_cfg.time_limit_sec,
                        mip_rel_gap=wf_cfg.mip_rel_gap,
                        strict_model=wf_cfg.strict_model,
                        strict_horizon=wf_cfg.strict_horizon,
                        params=wf_cfg.params,
                    )
                    cp_state["optimize"] = run_custom_optimization(parquet_path, wf_models_dir, opt_req, has_price)
                    completed_steps.append("optimize")
                    cp_info = _save_cp("optimize", completed_steps, cp_state)
                    if not _progress("optimizing_done", 95.0, f"Stage {opt_stage}/{total_stages} complete.", eta=0.2, cp_info=cp_info):
                        return 3

                summary = {
                    k: v
                    for k, v in cp_state.items()
                    if k not in {"pending_experiment_record", "pending_model_records"}
                }
                summary["assumptions"] = {
                    "has_price_column": has_price,
                    "dataset_version": ver.version,
                    "selected_model_for_inventory": chosen_model,
                    "validation_report_mapping_source": (ver.validation_report_json or {}).get("mapping_source"),
                }
                res_type = "full_workflow"
            else:
                raise ValueError(f"Unsupported job_type: {job_type}")

            summary_safe = to_json_safe(summary)
            result_path = attempt_dir / "result.json"
            res_sha = storage.write_json_atomic(result_path, summary_safe)

            rc = _check_stop("finalizing", 98.0)
            if rc is not None:
                return rc

        tel_final = _telemetry_snapshot(mon, storage.base_dir)
        tel_final["duration_sec"] = mon.metrics.duration_sec
        tel_final["cpu_avg_percent"] = mon.metrics.cpu_avg_percent
        tel_final["cpu_peak_percent"] = mon.metrics.cpu_peak_percent
        tel_final["available_ram_min_gb"] = mon.metrics.available_ram_min_gb
        tel_final["peak_rss_mb"] = mon.metrics.process_rss_peak_mb

        # Single fenced transaction publishes Experiment + ModelArtifacts + ResultRecord + Job completion atomically!
        ok = job_repo.publish_fenced_result_and_complete(
            job_id=job_id,
            worker_token=worker_token,
            result_id=f"res_{uuid.uuid4().hex[:20]}",
            owner_id=owner_id,
            dataset_id=dataset_id,
            dataset_version=ver.version,
            experiment_id=exp_id,
            result_type=res_type,
            summary_json=summary_safe,
            artifact_relpath=storage.relpath(result_path),
            artifact_sha256=res_sha,
            elapsed_sec=round(time.perf_counter() - t0, 2),
            message=f"Job {job_type} completed.",
            telemetry=tel_final,
            experiment_record=pending_exp_rec,
            model_records=pending_model_recs,
        )
        if not ok:
            _append_log(log_path, "WARN", "fence_rejected", "Stale worker refused result publication.")
            return 3
        _append_log(log_path, "INFO", "completed", f"Job {job_type} completed successfully.", tel_final)
        return 0
    except Exception as exc:
        _LOG.exception("Worker error on job %s: %s", job_id, exc)
        try:
            db.rollback()
        except Exception:
            pass
        pub_msg = _safe_public_error(exc)
        if log_path is not None:
            _append_log(log_path, "ERROR", "failed", pub_msg)
        try:
            JobRepository(db).mark_fenced_terminal(
                job_id,
                worker_token,
                status="failed",
                stage="failed",
                progress_pct=last_pct,
                elapsed_sec=round(time.perf_counter() - t0, 2),
                message=pub_msg,
                error_message=pub_msg,
            )
        except Exception:
            pass
        return 1
    finally:
        hb_stop.set()
        if hb_thread is not None:
            hb_thread.join(timeout=2.0)
        db.close()
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="OptiDemand API isolated job worker.")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--storage-dir", required=True)
    parser.add_argument("--lease-sec", type=int, default=120)
    args = parser.parse_args()

    db_url = os.environ.get("OPTIDEMAND_WORKER_DB_URL")
    token = os.environ.get("OPTIDEMAND_WORKER_TOKEN")
    env_name = os.environ.get("OPTIDEMAND_ENVIRONMENT", "development")
    if not db_url or not token:
        sys.exit(2)
    rc = execute_job(
        job_id=args.job_id,
        worker_token=token,
        database_url=db_url,
        storage_dir=Path(args.storage_dir),
        lease_sec=args.lease_sec,
        environment=env_name,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
