"""Isolated process-ownership, metadata-validation, and setup/start/stop tests (RC2 Assignment C).

Creates ONLY harmless isolated dummy Python processes and temp directories.
Never touches live ports 5173, 8000, or 8768 or existing `.optidemand_run/` state.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

_LIFECYCLE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "optidemand_lifecycle.py"
_SPEC = importlib.util.spec_from_file_location("optidemand_lifecycle", _LIFECYCLE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
lc = importlib.util.module_from_spec(_SPEC)
sys.modules["optidemand_lifecycle"] = lc
_SPEC.loader.exec_module(lc)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _dummy_meta(root: Path, *, pid: int, ft: str, exe: str, port: int, role: str = "api", **overrides) -> dict:
    rec = {
        "role": role,
        "pid": pid,
        "creation_time_filetime": ft,
        "executable": exe,
        "command_line_sha256": "a" * 64,
        "working_directory": str(root.resolve()),
        "host": "127.0.0.1",
        "port": port,
        "listener_pid": pid,
        "listener_creation_time_filetime": ft,
        "readiness_path": "/api/v1/ready" if role == "api" else "/",
    }
    meta = {
        "schema_version": 1,
        "application": "OptiDemand",
        "launch_id": str(uuid.uuid4()),
        "project_root": str(root.resolve()),
        "created_at_utc": "2026-12-29T12:00:00Z",
        "state": "partial_failure",
        "services": {role: rec},
    }
    meta.update(overrides)
    return meta


def test_python_and_node_version_guards_work_under_optimize_mode():
    ok, _ = lc.validate_python_version((3, 12, 13))
    assert ok is True
    ok, msg = lc.validate_python_version((3, 11, 9))
    assert ok is False and "3.12" in msg

    assert lc.is_supported_node_version("v20.19.0") is True
    assert lc.is_supported_node_version("v20.18.9") is False
    assert lc.is_supported_node_version("v22.11.0") is False
    assert lc.is_supported_node_version("v22.12.0") is True
    assert lc.is_supported_node_version("v26.15.0") is True

    # Confirm version check rejects 3.11 even under `python -O` (no assert used!)
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            (
                "import importlib.util, pathlib; "
                f"p = pathlib.Path({str(_LIFECYCLE_PATH)!r}); "
                "s = importlib.util.spec_from_file_location('lc', p); "
                "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                "raise SystemExit(0 if m.validate_python_version((3,11,0))[0] is False else 1)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_validate_lifecycle_record_rejects_bad_schema_and_non_loopback(tmp_path: Path):
    good = _dummy_meta(tmp_path, pid=1234, ft="134000000000000000", exe=sys.executable, port=8000)
    assert lc.validate_lifecycle_record(good, tmp_path)[0] is True

    bad_extra = dict(good, surprise=1)
    assert lc.validate_lifecycle_record(bad_extra, tmp_path)[0] is False

    bad_root = dict(good, project_root=str(tmp_path / "other"))
    assert lc.validate_lifecycle_record(bad_root, tmp_path)[0] is False

    bad_host = json.loads(json.dumps(good))
    bad_host["services"]["api"]["host"] = "0.0.0.0"
    assert lc.validate_lifecycle_record(bad_host, tmp_path)[0] is False

    bad_running = dict(good, state="running")
    assert lc.validate_lifecycle_record(bad_running, tmp_path)[0] is False


@pytest.mark.skipif(os.name != "nt", reason="Win32 handle ownership test")
def test_stop_refuses_legacy_pid_corrupt_meta_and_reused_pid_without_killing_unrelated(tmp_path: Path):
    run_dir = tmp_path / ".optidemand_run"
    run_dir.mkdir(parents=True)

    # Spawn a harmless unrelated dummy process (sleep loop).
    dummy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        # 1. Legacy raw api.pid -> refused with exit 4, dummy stays alive!
        pid_file = run_dir / "api.pid"
        pid_file.write_text(str(dummy.pid), encoding="utf-8")
        assert lc.cmd_stop(tmp_path) == lc.EXIT_OWNERSHIP
        assert dummy.poll() is None
        assert pid_file.exists()
        pid_file.unlink()

        # 2. Empty / corrupt lifecycle.json -> refused with exit 4, metadata preserved!
        lf = run_dir / "lifecycle.json"
        lf.write_text("", encoding="utf-8")
        assert lc.cmd_stop(tmp_path) == lc.EXIT_OWNERSHIP
        assert lf.exists()

        # 3. Simulated PID reuse (wrong FILETIME) -> refused with exit 4, dummy stays alive!
        info = lc.inspect_process_handle(dummy.pid, need_terminate=False)
        assert info is not None and info["handle"]
        try:
            real_ft = info["creation_time_filetime"]
            real_exe = info["executable"]
        finally:
            lc._close_handle(info["handle"])
        wrong_ft = str(int(real_ft) + 999999)
        meta_reuse = _dummy_meta(tmp_path, pid=dummy.pid, ft=wrong_ft, exe=real_exe, port=_free_port())
        lf.write_text(json.dumps(meta_reuse), encoding="utf-8")
        assert lc.cmd_stop(tmp_path) == lc.EXIT_OWNERSHIP
        assert dummy.poll() is None
        assert lf.exists()

        # 4. Matching FILETIME & exe but WRONG command line -> STILL refused!
        meta_wrong_cmd = _dummy_meta(tmp_path, pid=dummy.pid, ft=real_ft, exe=real_exe, port=_free_port())
        lf.write_text(json.dumps(meta_wrong_cmd), encoding="utf-8")
        assert lc.cmd_stop(tmp_path) == lc.EXIT_OWNERSHIP
        assert dummy.poll() is None
        assert lf.exists()
    finally:
        dummy.terminate()
        dummy.wait(timeout=5)

    # 5. Once process has exited, stop with valid metadata succeeds idempotently & cleans file!
    meta_dead = _dummy_meta(tmp_path, pid=dummy.pid, ft="134000000000000000", exe=sys.executable, port=_free_port())
    (run_dir / "lifecycle.json").write_text(json.dumps(meta_dead), encoding="utf-8")
    assert lc.cmd_stop(tmp_path) == lc.EXIT_OK
    assert not (run_dir / "lifecycle.json").exists()
    # Second stop is idempotent!
    assert lc.cmd_stop(tmp_path) == lc.EXIT_OK


@pytest.mark.skipif(os.name != "nt", reason="Win32 lock & start preflight test")
def test_start_respects_lock_and_port_conflict_without_touching_listener(tmp_path: Path):
    # Create minimal prerequisite stubs so preflight reaches lock & port check
    (tmp_path / ".venv" / "Scripts").mkdir(parents=True)
    (tmp_path / ".venv" / "Scripts" / "python.exe").write_bytes(b"")
    (tmp_path / "frontend" / "dist").mkdir(parents=True)
    (tmp_path / "frontend" / "dist" / "index.html").write_text("<html>OptiDemand</html>", encoding="utf-8")
    (tmp_path / "frontend" / "node_modules" / "vite" / "bin").mkdir(parents=True)
    (tmp_path / "frontend" / "node_modules" / "vite" / "bin" / "vite.js").write_text("", encoding="utf-8")

    run_dir = tmp_path / ".optidemand_run"
    run_dir.mkdir()
    lock = run_dir / "lifecycle.lock"
    lock.write_text("held", encoding="utf-8")
    assert lc.cmd_start(tmp_path, api_port=_free_port(), ui_port=_free_port(), no_browser=True) == lc.EXIT_LOCK
    lock.unlink()

    # Bind an unrelated dummy TCP listener on a free port -> start must return EXIT_PORT without killing it
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    busy_port = int(sock.getsockname()[1])
    try:
        assert lc.cmd_start(tmp_path, api_port=busy_port, ui_port=_free_port(), no_browser=True) == lc.EXIT_PORT
    finally:
        sock.close()
