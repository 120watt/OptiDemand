"""System resource monitoring, pre-flight safety checks, and adaptive memory budgeting."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil


def _bytes_to_mb(num_bytes: int | float) -> float:
    return round(float(num_bytes) / (1024**2), 2)


def _bytes_to_gb(num_bytes: int | float) -> float:
    return round(float(num_bytes) / (1024**3), 2)


def directory_size_bytes(path: Path) -> int:
    """Return total file size inside a directory (0 if absent)."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                total += fpath.stat().st_size
            except OSError:
                continue
    return total


@dataclass(frozen=True)
class SystemSnapshot:
    total_ram_gb: float
    available_ram_gb: float
    used_ram_percent: float
    disk_free_gb: float
    disk_total_gb: float
    cpu_percent: float
    process_rss_mb: float
    physical_cores: int | None
    logical_cores: int | None


def take_system_snapshot(disk_path: Path | None = None) -> SystemSnapshot:
    """Capture a point-in-time snapshot of RAM, disk, CPU, and current process RSS."""
    vm = psutil.virtual_memory()
    target = disk_path if disk_path is not None else Path.cwd()
    # Walk up until path exists (for disk_usage on yet-to-be-created output dirs).
    while not target.exists() and target != target.parent:
        target = target.parent
    du = psutil.disk_usage(str(target))
    proc = psutil.Process()
    return SystemSnapshot(
        total_ram_gb=_bytes_to_gb(vm.total),
        available_ram_gb=_bytes_to_gb(vm.available),
        used_ram_percent=round(float(vm.percent), 1),
        disk_free_gb=_bytes_to_gb(du.free),
        disk_total_gb=_bytes_to_gb(du.total),
        cpu_percent=round(float(psutil.cpu_percent(interval=0.1)), 1),
        process_rss_mb=_bytes_to_mb(proc.memory_info().rss),
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(logical=True),
    )


@dataclass(frozen=True)
class ResourceBudget:
    duckdb_memory_limit_gb: float
    threads: int
    available_ram_gb_at_start: float
    disk_free_gb_at_start: float
    notes: str


def compute_safe_budget(
    disk_path: Path,
    min_free_ram_gb: float = 2.0,
    min_free_disk_gb: float = 10.0,
    max_duckdb_memory_gb: float = 6.0,
    duckdb_ram_fraction: float = 0.45,
    max_threads: int = 6,
) -> ResourceBudget:
    """Compute a conservative DuckDB memory/thread budget from live machine headroom.

    Note: DuckDB ``memory_limit`` does NOT strictly bound total Python/OS process RSS,
    so we cap it conservatively below available RAM and reserve headroom for the OS.
    """
    snap = take_system_snapshot(disk_path)
    if snap.available_ram_gb < min_free_ram_gb:
        raise MemoryError(
            f"Unsafe memory pressure: only {snap.available_ram_gb:.2f} GB RAM free "
            f"(minimum required: {min_free_ram_gb:.2f} GB). Close heavy applications and retry."
        )
    if snap.disk_free_gb < min_free_disk_gb:
        raise OSError(
            f"Insufficient disk space at {disk_path}: only {snap.disk_free_gb:.2f} GB free "
            f"(minimum required: {min_free_disk_gb:.2f} GB)."
        )

    duck_gb = min(max_duckdb_memory_gb, max(1.0, snap.available_ram_gb * duckdb_ram_fraction))
    duck_gb = round(duck_gb, 2)
    phys = snap.physical_cores or 4
    threads = max(1, min(max_threads, phys // 2 if snap.available_ram_gb < 6.0 else phys))

    note = (
        f"Adapted budget from {snap.available_ram_gb:.2f} GB free RAM / "
        f"{snap.disk_free_gb:.2f} GB free disk; DuckDB memory_limit is advisory, not a hard RSS cap."
    )
    return ResourceBudget(
        duckdb_memory_limit_gb=duck_gb,
        threads=threads,
        available_ram_gb_at_start=snap.available_ram_gb,
        disk_free_gb_at_start=snap.disk_free_gb,
        notes=note,
    )


@dataclass
class StageMetrics:
    stage_name: str
    started_at_utc: str = ""
    finished_at_utc: str = ""
    duration_sec: float = 0.0
    available_ram_start_gb: float = 0.0
    available_ram_min_gb: float = 0.0
    process_rss_start_mb: float = 0.0
    process_rss_peak_mb: float = 0.0
    process_rss_end_mb: float = 0.0
    cpu_avg_percent: float = 0.0
    cpu_peak_percent: float = 0.0
    temp_disk_peak_mb: float = 0.0
    processed_rows: int = 0
    rows_per_sec: float = 0.0
    input_bytes: int = 0
    output_bytes: int = 0
    compression_ratio: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class ResourceMonitor:
    """Context manager sampling process RSS, available RAM, CPU, and temp disk usage."""

    def __init__(
        self,
        stage_name: str,
        sample_interval_sec: float = 0.25,
        temp_dir: Path | None = None,
    ) -> None:
        self.stage_name = stage_name
        self.sample_interval_sec = sample_interval_sec
        self.temp_dir = temp_dir
        self._proc = psutil.Process()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._cpu_samples: list[float] = []
        self._peak_rss_bytes = 0
        self._min_avail_bytes = 0
        self._peak_temp_bytes = 0
        self.metrics = StageMetrics(stage_name=stage_name)

    def _sample_once(self) -> None:
        try:
            rss = self._proc.memory_info().rss
            vm = psutil.virtual_memory()
            cpu = psutil.cpu_percent(interval=None)
            self._peak_rss_bytes = max(self._peak_rss_bytes, rss)
            self._min_avail_bytes = min(self._min_avail_bytes, vm.available)
            self._cpu_samples.append(cpu)
            if self.temp_dir is not None and self.temp_dir.exists():
                self._peak_temp_bytes = max(self._peak_temp_bytes, directory_size_bytes(self.temp_dir))
        except (psutil.Error, OSError):
            pass

    def _loop(self) -> None:
        while not self._stop_event.wait(self.sample_interval_sec):
            self._sample_once()

    def set_work_counts(
        self,
        processed_rows: int = 0,
        input_bytes: int = 0,
        output_bytes: int = 0,
        **extra: Any,
    ) -> None:
        self.metrics.processed_rows = int(processed_rows)
        self.metrics.input_bytes = int(input_bytes)
        self.metrics.output_bytes = int(output_bytes)
        if output_bytes > 0 and input_bytes > 0:
            self.metrics.compression_ratio = round(input_bytes / output_bytes, 3)
        self.metrics.extra.update(extra)

    def __enter__(self) -> ResourceMonitor:
        psutil.cpu_percent(interval=None)  # prime CPU counter
        vm = psutil.virtual_memory()
        rss = self._proc.memory_info().rss
        self._peak_rss_bytes = rss
        self._min_avail_bytes = vm.available
        self._peak_temp_bytes = (
            directory_size_bytes(self.temp_dir) if self.temp_dir and self.temp_dir.exists() else 0
        )
        self.metrics.started_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.metrics.available_ram_start_gb = _bytes_to_gb(vm.available)
        self.metrics.process_rss_start_mb = _bytes_to_mb(rss)
        self._t0 = time.perf_counter()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name=f"mon-{self.stage_name}", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()
        duration = max(time.perf_counter() - self._t0, 1e-6)
        self.metrics.finished_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.metrics.duration_sec = round(duration, 3)
        self.metrics.available_ram_min_gb = _bytes_to_gb(self._min_avail_bytes)
        self.metrics.process_rss_peak_mb = _bytes_to_mb(self._peak_rss_bytes)
        self.metrics.process_rss_end_mb = _bytes_to_mb(self._proc.memory_info().rss)
        self.metrics.temp_disk_peak_mb = _bytes_to_mb(self._peak_temp_bytes)
        if self._cpu_samples:
            self.metrics.cpu_avg_percent = round(sum(self._cpu_samples) / len(self._cpu_samples), 1)
            self.metrics.cpu_peak_percent = round(max(self._cpu_samples), 1)
        if self.metrics.processed_rows > 0:
            self.metrics.rows_per_sec = round(self.metrics.processed_rows / duration, 1)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


@dataclass(frozen=True)
class WorkerAdmissionDecision:
    admitted: bool
    status: str  # "admitted" | "insufficient_ram" | "insufficient_disk"
    estimated_worker_rss_gb: float
    os_headroom_gb: float
    required_ram_gb: float
    available_ram_gb: float
    required_disk_gb: float
    disk_free_gb: float
    reason: str
    recommended_wait_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_worker_rss_gb(
    historical_peaks_mb: list[float],
    fallback_gb: float = 6.2,
    safety_factor: float = 1.10,
) -> tuple[float, str]:
    """Estimate worker peak RSS from genuine measured historical peaks.

    Uses max observed peak RSS × safety_factor (never fabricates measurements).
    Falls back explicitly to ``fallback_gb`` when no measured peaks exist yet.
    """
    valid = [float(x) for x in historical_peaks_mb if x is not None and float(x) > 0.0]
    if valid:
        est_gb = round((max(valid) / 1024.0) * safety_factor, 2)
        return est_gb, f"max_historical_peak_mb={max(valid):.1f}x{safety_factor:.2f}(n={len(valid)})"
    return round(float(fallback_gb) * safety_factor, 2), f"fallback_estimate_gb={fallback_gb:.2f}x{safety_factor:.2f}"


def check_worker_admission(
    disk_path: Path,
    *,
    estimated_worker_rss_gb: float,
    os_headroom_gb: float = 1.5,
    min_free_disk_gb: float = 5.0,
    snapshot: SystemSnapshot | None = None,
) -> WorkerAdmissionDecision:
    """Decide whether a heavy worker can safely start without exhausting RAM/disk."""
    snap = snapshot if snapshot is not None else take_system_snapshot(disk_path)
    required_ram_gb = round(float(estimated_worker_rss_gb) + float(os_headroom_gb), 2)
    required_disk_gb = round(float(min_free_disk_gb), 2)

    if snap.disk_free_gb < required_disk_gb:
        return WorkerAdmissionDecision(
            admitted=False,
            status="insufficient_disk",
            estimated_worker_rss_gb=round(float(estimated_worker_rss_gb), 2),
            os_headroom_gb=round(float(os_headroom_gb), 2),
            required_ram_gb=required_ram_gb,
            available_ram_gb=snap.available_ram_gb,
            required_disk_gb=required_disk_gb,
            disk_free_gb=snap.disk_free_gb,
            reason=(
                f"Free disk {snap.disk_free_gb:.2f} GB < required {required_disk_gb:.2f} GB "
                f"at {disk_path}."
            ),
            recommended_wait_sec=30.0,
        )

    if snap.available_ram_gb < required_ram_gb:
        deficit = required_ram_gb - snap.available_ram_gb
        return WorkerAdmissionDecision(
            admitted=False,
            status="insufficient_ram",
            estimated_worker_rss_gb=round(float(estimated_worker_rss_gb), 2),
            os_headroom_gb=round(float(os_headroom_gb), 2),
            required_ram_gb=required_ram_gb,
            available_ram_gb=snap.available_ram_gb,
            required_disk_gb=required_disk_gb,
            disk_free_gb=snap.disk_free_gb,
            reason=(
                f"Available RAM {snap.available_ram_gb:.2f} GB < required {required_ram_gb:.2f} GB "
                f"(est worker {estimated_worker_rss_gb:.2f} GB + OS headroom {os_headroom_gb:.2f} GB; "
                f"shortfall {deficit:.2f} GB)."
            ),
            recommended_wait_sec=15.0,
        )

    return WorkerAdmissionDecision(
        admitted=True,
        status="admitted",
        estimated_worker_rss_gb=round(float(estimated_worker_rss_gb), 2),
        os_headroom_gb=round(float(os_headroom_gb), 2),
        required_ram_gb=required_ram_gb,
        available_ram_gb=snap.available_ram_gb,
        required_disk_gb=required_disk_gb,
        disk_free_gb=snap.disk_free_gb,
        reason=(
            f"Admitted: RAM {snap.available_ram_gb:.2f} GB >= {required_ram_gb:.2f} GB; "
            f"disk {snap.disk_free_gb:.2f} GB >= {required_disk_gb:.2f} GB."
        ),
        recommended_wait_sec=0.0,
    )


def wait_for_worker_admission(
    disk_path: Path,
    *,
    estimated_worker_rss_gb: float,
    os_headroom_gb: float = 1.5,
    min_free_disk_gb: float = 5.0,
    max_wait_sec: float = 0.0,
    poll_interval_sec: float = 5.0,
    on_wait=None,
    should_stop=None,
) -> WorkerAdmissionDecision:
    """Check admission and optionally wait cooperatively up to ``max_wait_sec``."""
    deadline = time.monotonic() + max(0.0, float(max_wait_sec))
    while True:
        dec = check_worker_admission(
            disk_path,
            estimated_worker_rss_gb=estimated_worker_rss_gb,
            os_headroom_gb=os_headroom_gb,
            min_free_disk_gb=min_free_disk_gb,
        )
        if dec.admitted:
            return dec
        if should_stop is not None and should_stop():
            return dec
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return dec
        if on_wait is not None:
            on_wait(dec, remaining)
        time.sleep(min(max(0.1, poll_interval_sec), remaining))
