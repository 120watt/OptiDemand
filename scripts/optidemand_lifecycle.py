"""Safe Windows/local lifecycle manager for OptiDemand (RC2 Assignment C).

Replaces unsafe raw-PID recursive kills with strict process-ownership verification:
- Records schema-validated `.optidemand_run/lifecycle.json` containing PID, exact Win32
  creation FILETIME (decimal string), executable path, command-line SHA-256, canonical
  project root, launch UUID, loopback host/port, and listener identity.
- Acquires an exclusive lockfile around lifecycle mutations.
- Opens and verifies process handles BEFORE termination (eliminating PID-reuse races).
- Refuses ambiguous/legacy raw PID files, wrong project roots, or mismatched identities.
- Performs transactional rollback on partial startup failure touching ONLY owned handles.

Exit codes:
  0 = success
  1 = prerequisite / setup failure
  2 = port conflict / already running
  3 = readiness check failure
  4 = process ownership mismatch / invalid metadata
  5 = incomplete cleanup / failed stop
  6 = lifecycle lock conflict
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wintypes
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
APP_NAME = "OptiDemand"
ALLOWED_STATES = frozenset({"starting", "running", "stopping", "partial_failure"})
ALLOWED_TOP_KEYS = frozenset(
    {
        "schema_version",
        "application",
        "launch_id",
        "project_root",
        "created_at_utc",
        "state",
        "services",
    }
)
ALLOWED_SVC_KEYS = frozenset(
    {
        "role",
        "pid",
        "creation_time_filetime",
        "executable",
        "command_line_sha256",
        "working_directory",
        "host",
        "port",
        "listener_pid",
        "listener_creation_time_filetime",
        "readiness_path",
    }
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DIGITS_RE = re.compile(r"^[0-9]+$")
_NODE_VER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)")

EXIT_OK = 0
EXIT_PREREQ = 1
EXIT_PORT = 2
EXIT_READY = 3
EXIT_OWNERSHIP = 4
EXIT_CLEANUP = 5
EXIT_LOCK = 6

# Win32 constants
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_TERMINATE = 0x0001
_SYNCHRONIZE = 0x00100000
_WAIT_OBJECT_0 = 0x00000000
_WAIT_TIMEOUT = 0x00000102
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000


def _now_utc_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canon_path(path: Path | str) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _cmdline_digest(argv: list[str]) -> str:
    return _sha256_text("\x00".join(argv))


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def is_supported_node_version(version_str: str) -> bool:
    """Match Vite 8 engine constraint: ^20.19.0 || >=22.12.0."""
    m = _NODE_VER_RE.match(version_str.strip())
    if not m:
        return False
    major, minor = int(m.group(1)), int(m.group(2))
    return (major == 20 and minor >= 19) or (major == 22 and minor >= 12) or major >= 23


def validate_python_version(version_info: tuple[int, int, int] | None = None) -> tuple[bool, str]:
    vi = version_info or (sys.version_info.major, sys.version_info.minor, sys.version_info.micro)
    if vi[:2] != (3, 12):
        return False, f"Python 3.12 is required; found {vi[0]}.{vi[1]}.{vi[2]}."
    return True, f"Python {vi[0]}.{vi[1]}.{vi[2]}"


def validate_lifecycle_record(data: Any, expected_root: Path) -> tuple[bool, str]:
    """Strictly validate `.optidemand_run/lifecycle.json` without trusting raw PIDs."""
    if not isinstance(data, dict):
        return False, "Lifecycle metadata must be a JSON object."
    unknown = set(data.keys()) - ALLOWED_TOP_KEYS
    if unknown:
        return False, f"Unexpected lifecycle fields: {sorted(unknown)}"
    missing = ALLOWED_TOP_KEYS - set(data.keys())
    if missing:
        return False, f"Missing required lifecycle fields: {sorted(missing)}"
    if data["schema_version"] != SCHEMA_VERSION or isinstance(data["schema_version"], bool):
        return False, f"Unsupported lifecycle schema_version: {data['schema_version']!r}"
    if data["application"] != APP_NAME:
        return False, f"Unexpected application field: {data['application']!r}"
    try:
        parsed_uuid = uuid.UUID(str(data["launch_id"]))
        if str(parsed_uuid) != str(data["launch_id"]).lower():
            raise ValueError("non-canonical uuid")
    except Exception:
        return False, f"Invalid launch_id UUID: {data['launch_id']!r}"
    if _canon_path(str(data["project_root"])) != _canon_path(expected_root):
        return False, (
            f"Project root mismatch: metadata={data['project_root']!r}, "
            f"expected={str(expected_root.resolve())!r}"
        )
    if data["state"] not in ALLOWED_STATES:
        return False, f"Invalid lifecycle state: {data['state']!r}"
    services = data["services"]
    if not isinstance(services, dict):
        return False, "services must be an object."
    for role, rec in services.items():
        if role not in ("api", "ui"):
            return False, f"Unexpected service role: {role!r}"
        if not isinstance(rec, dict):
            return False, f"Service {role!r} record must be an object."
        s_unknown = set(rec.keys()) - ALLOWED_SVC_KEYS
        s_missing = ALLOWED_SVC_KEYS - set(rec.keys())
        if s_unknown or s_missing:
            return False, f"Service {role!r} schema mismatch (unknown={sorted(s_unknown)}, missing={sorted(s_missing)})"
        if rec["role"] != role:
            return False, f"Service role mismatch for {role!r}: {rec['role']!r}"
        for pid_key in ("pid", "listener_pid"):
            pv = rec[pid_key]
            if isinstance(pv, bool) or not isinstance(pv, int) or pv <= 0:
                return False, f"Invalid {pid_key} for {role!r}: {pv!r}"
        for ft_key in ("creation_time_filetime", "listener_creation_time_filetime"):
            ft = rec[ft_key]
            if not isinstance(ft, str) or not _DIGITS_RE.match(ft) or int(ft) <= 0:
                return False, f"Invalid {ft_key} for {role!r}: {ft!r}"
        if not isinstance(rec["command_line_sha256"], str) or not _SHA256_RE.match(rec["command_line_sha256"]):
            return False, f"Invalid command_line_sha256 for {role!r}"
        if rec["host"] != "127.0.0.1":
            return False, f"Non-loopback host rejected for {role!r}: {rec['host']!r}"
        port = rec["port"]
        if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
            return False, f"Invalid port for {role!r}: {port!r}"
        exe = rec["executable"]
        if not isinstance(exe, str) or not exe.strip():
            return False, f"Invalid executable for {role!r}"
    if data["state"] == "running" and not set(services.keys()).issuperset({"api", "ui"}):
        return False, "Running state must record both 'api' and 'ui' services."
    return True, "ok"


@contextmanager
def _lifecycle_lock(run_dir: Path, timeout_sec: float = 2.0):
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / "lifecycle.lock"
    deadline = time.monotonic() + timeout_sec
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            payload = json.dumps({"pid": os.getpid(), "created_at_utc": _now_utc_iso()})
            os.write(fd, payload.encode("utf-8"))
            os.close(fd)
            fd = None
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Lifecycle lock is held: {lock_path}") from None
            time.sleep(0.1)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


# --- Windows-safe handle inspection & termination ---

class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


def _win32_kernel32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
    ]
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.TerminateProcess.restype = wintypes.BOOL
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.WaitForSingleObject.restype = wintypes.DWORD
    return k32


def inspect_process_handle(pid: int, *, need_terminate: bool = False) -> dict[str, Any] | None:
    """Open process handle and return identity (`creation_time_filetime`, `executable`, `handle`).

    Returns None when the PID does not exist. Caller MUST close `handle` if returned.
    """
    if os.name != "nt":
        raise NotImplementedError("Win32 handle inspection is implemented for Windows hosts.")
    k32 = _win32_kernel32()
    access = _PROCESS_QUERY_LIMITED_INFORMATION | _SYNCHRONIZE
    if need_terminate:
        access |= _PROCESS_TERMINATE
    handle = k32.OpenProcess(access, False, int(pid))
    if not handle:
        err = ctypes.get_last_error()
        # ERROR_INVALID_PARAMETER (87) -> PID does not exist
        if err == 87:
            return None
        return {"error": f"OpenProcess failed for PID {pid} (win32 error {err})", "handle": None}
    ft_create = _FILETIME()
    ft_exit = _FILETIME()
    ft_kernel = _FILETIME()
    ft_user = _FILETIME()
    if not k32.GetProcessTimes(handle, ctypes.byref(ft_create), ctypes.byref(ft_exit), ctypes.byref(ft_kernel), ctypes.byref(ft_user)):
        err = ctypes.get_last_error()
        k32.CloseHandle(handle)
        return {"error": f"GetProcessTimes failed for PID {pid} (win32 error {err})", "handle": None}
    filetime = (int(ft_create.dwHighDateTime) << 32) | int(ft_create.dwLowDateTime)
    buf_len = wintypes.DWORD(1024)
    buf = ctypes.create_unicode_buffer(1024)
    exe_path = ""
    if k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
        exe_path = buf.value
    # Already exited if WaitForSingleObject(0) == WAIT_OBJECT_0
    is_exited = k32.WaitForSingleObject(handle, 0) == _WAIT_OBJECT_0
    return {
        "handle": handle,
        "pid": int(pid),
        "creation_time_filetime": str(filetime),
        "executable": exe_path,
        "is_exited": is_exited,
        "error": None,
    }


def _close_handle(handle: Any) -> None:
    if handle:
        _win32_kernel32().CloseHandle(handle)


def _port_listening_pid(host: str, port: int) -> int | None:
    """Return owning PID of a TCP listener on (host, port), or None if free."""
    if os.name == "nt":
        ps = (
            f"$c = Get-NetTCPConnection -LocalAddress '{host}' -LocalPort {int(port)} "
            "-State Listen -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty OwningProcess; "
            "if ($c) { Write-Output $c }"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            check=False,
        )
        out = proc.stdout.strip()
        if out.isdigit():
            return int(out)
        # Fallback check wildcard listener 0.0.0.0 on the same port
        ps2 = (
            f"$c = Get-NetTCPConnection -LocalPort {int(port)} "
            "-State Listen -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty OwningProcess; "
            "if ($c) { Write-Output $c }"
        )
        proc2 = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps2],
            capture_output=True,
            text=True,
            check=False,
        )
        out2 = proc2.stdout.strip()
        if out2.isdigit():
            return int(out2)
        # Restricted Windows sessions may hide listener ownership from CIM.
        # Check bind availability without connecting to the other service.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                probe.bind((host, port))
            except OSError:
                return -1
        return None
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return -1 if sock.connect_ex((host, port)) == 0 else None


def _get_cmdline_windows(pid: int) -> str | None:
    ps = (
        f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}' "
        "-ErrorAction SilentlyContinue; if ($p -and $p.CommandLine) { [Console]::Out.Write($p.CommandLine) }"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 and proc.stdout else None


def _verify_live_ownership(rec: dict[str, Any], *, need_terminate: bool = False) -> tuple[str, Any | None, str]:
    """Verify live process matches recorded PID, creation FILETIME, executable, and command identity.

    Returns (status, open_handle_or_None, message).
    status in {"match", "exited", "mismatch"}.
    Caller MUST close open handle if non-None.
    """
    info = inspect_process_handle(int(rec["pid"]), need_terminate=need_terminate)
    if info is None:
        return "exited", None, f"PID {rec['pid']} is no longer running."
    if info.get("error"):
        return "mismatch", None, str(info["error"])
    handle = info["handle"]
    if info["is_exited"]:
        _close_handle(handle)
        return "exited", None, f"PID {rec['pid']} already exited."
    if info["creation_time_filetime"] != rec["creation_time_filetime"]:
        _close_handle(handle)
        return (
            "mismatch",
            None,
            f"PID reuse detected for {rec['role']} (PID {rec['pid']}): "
            f"expected FILETIME {rec['creation_time_filetime']}, live {info['creation_time_filetime']}.",
        )
    if _canon_path(info["executable"]) != _canon_path(rec["executable"]):
        _close_handle(handle)
        return (
            "mismatch",
            None,
            f"Executable mismatch for {rec['role']}: expected {rec['executable']!r}, live {info['executable']!r}.",
        )
    # Require command-line marker confirming role & project scope when readable.
    live_cmd = _get_cmdline_windows(int(rec["pid"]))
    if live_cmd is None:
        _close_handle(handle)
        return "mismatch", None, f"Could not verify command line for {rec['role']} (PID {rec['pid']})."
    role = rec["role"]
    if role == "api":
        expected_ok = (
            "optidemand.api.main:app" in live_cmd
            and f"--host {rec['host']}" in live_cmd
            and (f"--port {rec['port']}" in live_cmd or f"--port={rec['port']}" in live_cmd)
        )
    else:
        norm_cmd = live_cmd.replace("\\", "/").lower()
        norm_wd = str(Path(rec["working_directory"]).resolve()).replace("\\", "/").lower()
        expected_ok = (
            "vite.js" in norm_cmd
            and norm_wd in norm_cmd
            and f"--host {rec['host']}" in live_cmd
            and (f"--port {rec['port']}" in live_cmd or f"--port={rec['port']}" in live_cmd)
        )
    if not expected_ok:
        _close_handle(handle)
        return "mismatch", None, f"Command line identity mismatch for {role} (PID {rec['pid']})."
    return "match", handle, "verified"


def _terminate_verified_handle(handle: Any, grace_sec: float = 5.0) -> bool:
    """Terminate an already-verified open Windows process handle and confirm exit."""
    k32 = _win32_kernel32()
    if k32.WaitForSingleObject(handle, 0) == _WAIT_OBJECT_0:
        return True
    if not k32.TerminateProcess(handle, 0):
        # Process may have just exited cleanly.
        return k32.WaitForSingleObject(handle, int(grace_sec * 1000)) == _WAIT_OBJECT_0
    return k32.WaitForSingleObject(handle, int(grace_sec * 1000)) == _WAIT_OBJECT_0


def _http_get_text(url: str, timeout: float = 2.5) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return int(resp.status), resp.read().decode("utf-8", errors="replace")


def _wait_for_api_ready(host: str, port: int, timeout_sec: float = 25.0) -> tuple[bool, str]:
    url = f"http://{host}:{port}/api/v1/ready"
    deadline = time.monotonic() + timeout_sec
    last_err = "no response"
    while time.monotonic() < deadline:
        try:
            code, body = _http_get_text(url, timeout=2.0)
            data = json.loads(body)
            if (
                code == 200
                and data.get("status") == "ready"
                and data.get("database_ok") is True
                and data.get("storage_ok") is True
            ):
                return True, "ready"
            last_err = f"HTTP {code}: status={data.get('status')!r}, db={data.get('database_ok')!r}, storage={data.get('storage_ok')!r}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.4)
    return False, f"API readiness failed at {url}: {last_err}"


def _wait_for_ui_ready(host: str, port: int, timeout_sec: float = 20.0) -> tuple[bool, str]:
    url = f"http://{host}:{port}/"
    deadline = time.monotonic() + timeout_sec
    last_err = "no response"
    while time.monotonic() < deadline:
        try:
            code, body = _http_get_text(url, timeout=2.0)
            if code == 200 and "OptiDemand" in body and "<div id=\"root\"" in body:
                return True, "ready"
            last_err = f"HTTP {code} did not match OptiDemand frontend HTML signature"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.4)
    return False, f"UI readiness failed at {url}: {last_err}"


def _rollback_handles(handles: list[tuple[str, Any]]) -> list[str]:
    failures: list[str] = []
    for role, handle in reversed(handles):
        try:
            if not _terminate_verified_handle(handle, grace_sec=5.0):
                failures.append(role)
        finally:
            _close_handle(handle)
    return failures


def _detect_node_exe() -> str | None:
    return shutil.which("node") or shutil.which("node.exe")


def _detect_npm_cmd() -> str | None:
    return shutil.which("npm.cmd") or shutil.which("npm")


def cmd_setup(root: Path, *, with_ml: bool = True, with_dev: bool = False) -> int:
    print(f"[OptiDemand Setup] Project root: {root}")
    py_exe = root / ".venv" / "Scripts" / "python.exe"
    uv_exe = shutil.which("uv") or shutil.which("uv.exe")

    if not py_exe.exists():
        if not uv_exe:
            print("[ERROR] Missing .venv and 'uv' is not on PATH. Install Python 3.12 and uv: https://docs.astral.sh/uv/")
            return EXIT_PREREQ
        print("[INFO] Creating Python 3.12 virtual environment via uv...")
        rc = subprocess.run([uv_exe, "venv", "--python", "3.12", str(root / ".venv")], check=False).returncode
        if rc != 0:
            print(f"[ERROR] uv venv failed with exit code {rc}.")
            return EXIT_PREREQ

    ver_proc = subprocess.run(
        [str(py_exe), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')"],
        capture_output=True,
        text=True,
        check=False,
    )
    if ver_proc.returncode != 0:
        print("[ERROR] Failed to inspect Python version inside .venv.")
        return EXIT_PREREQ
    parts = [int(x) for x in ver_proc.stdout.strip().split(".")[:3]]
    ok, msg = validate_python_version((parts[0], parts[1], parts[2]))
    if not ok:
        print(f"[ERROR] {msg}")
        return EXIT_PREREQ
    print(f"[INFO] {msg} verified (no assert).")

    extras = ["api"]
    if with_ml:
        extras.append("ml")
    if with_dev:
        extras.append("dev")
    target = f"{root}[{','.join(extras)}]"
    if uv_exe:
        print(f"[INFO] Installing Python dependencies: {target}")
        rc = subprocess.run([uv_exe, "pip", "install", "--python", str(py_exe), "-e", target], check=False).returncode
        if rc != 0:
            print(f"[ERROR] uv pip install failed with exit code {rc}.")
            return EXIT_PREREQ
    else:
        print("[WARN] 'uv' not found on PATH; verifying existing .venv imports only (no global pip used).")

    # Required runtime import smoke check
    required_mods = ["fastapi", "uvicorn", "sqlalchemy", "alembic", "scipy", "numpy", "pandas", "polars", "duckdb"]
    if with_ml:
        required_mods.extend(["lightgbm", "sklearn"])
    imp_code = f"import importlib; [importlib.import_module(m) for m in {required_mods!r}]; print('Imports OK')"
    if subprocess.run([str(py_exe), "-c", imp_code], check=False).returncode != 0:
        print("[ERROR] Required Python package imports failed inside .venv.")
        return EXIT_PREREQ

    node_exe = _detect_node_exe()
    npm_cmd = _detect_npm_cmd()
    if not node_exe or not npm_cmd:
        print("[ERROR] Node.js and npm.cmd are required on PATH.")
        return EXIT_PREREQ
    node_ver = subprocess.run([node_exe, "--version"], capture_output=True, text=True, check=False).stdout.strip()
    if not is_supported_node_version(node_ver):
        print(f"[ERROR] Unsupported Node.js version {node_ver!r}. Vite 8 requires ^20.19.0 || >=22.12.0.")
        return EXIT_PREREQ
    print(f"[INFO] Node.js {node_ver} verified.")

    fe_dir = root / "frontend"
    install_cmd = [npm_cmd, "ci"] if (fe_dir / "package-lock.json").exists() else [npm_cmd, "install"]
    print(f"[INFO] Installing frontend dependencies via {' '.join(install_cmd)}...")
    if subprocess.run(install_cmd, cwd=str(fe_dir), check=False).returncode != 0:
        print("[ERROR] Frontend dependency installation failed.")
        return EXIT_PREREQ

    print("[INFO] Building frontend production bundle...")
    if subprocess.run([npm_cmd, "run", "build"], cwd=str(fe_dir), check=False).returncode != 0:
        print("[ERROR] Frontend production build failed.")
        return EXIT_PREREQ
    if not (fe_dir / "dist" / "index.html").exists():
        print("[ERROR] Missing frontend/dist/index.html after build.")
        return EXIT_PREREQ

    # Ensure configured SQLite directory exists before running Alembic against the same settings.
    print("[INFO] Running Alembic database migrations...")
    alembic_rc = subprocess.run([str(py_exe), "-m", "alembic", "upgrade", "head"], cwd=str(root), check=False).returncode
    if alembic_rc != 0:
        print(f"[ERROR] Alembic upgrade failed with exit code {alembic_rc}.")
        return EXIT_PREREQ

    # Verify API app factory imports cleanly with current config.
    if subprocess.run([str(py_exe), "-c", "import optidemand.api.main"], cwd=str(root), check=False).returncode != 0:
        print("[ERROR] FastAPI application import smoke check failed.")
        return EXIT_PREREQ

    print("[OK] OptiDemand setup complete. Run Start-OptiDemand.cmd to launch locally.")
    return EXIT_OK


def cmd_start(root: Path, *, api_port: int, ui_port: int, no_browser: bool) -> int:
    run_dir = root / ".optidemand_run"
    lifecycle_path = run_dir / "lifecycle.json"
    host = "127.0.0.1"
    py_exe = root / ".venv" / "Scripts" / "python.exe"
    fe_dir = root / "frontend"
    vite_js = fe_dir / "node_modules" / "vite" / "bin" / "vite.js"
    node_exe = _detect_node_exe()

    if not py_exe.exists() or not (fe_dir / "dist" / "index.html").exists() or not vite_js.exists() or not node_exe:
        print("[ERROR] Missing prerequisites (.venv, node, frontend/dist, or vite). Run Setup-OptiDemand.cmd first.")
        return EXIT_PREREQ

    try:
        with _lifecycle_lock(run_dir):
            # Refuse duplicate start if a verified lifecycle record is already live.
            if lifecycle_path.exists():
                try:
                    existing = json.loads(lifecycle_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    print(f"[ERROR] Existing lifecycle.json is corrupt ({exc}). Run Stop-OptiDemand.cmd or inspect manually.")
                    return EXIT_OWNERSHIP
                ok, reason = validate_lifecycle_record(existing, root)
                if not ok:
                    print(f"[ERROR] Existing lifecycle.json invalid: {reason}")
                    return EXIT_OWNERSHIP
                still_live = []
                for role, rec in existing["services"].items():
                    st, handle, _ = _verify_live_ownership(rec, need_terminate=False)
                    if handle:
                        _close_handle(handle)
                    if st == "match":
                        still_live.append(role)
                    elif st == "mismatch":
                        print(f"[ERROR] Existing lifecycle.json ownership mismatch on {role}; refusing to overwrite.")
                        return EXIT_OWNERSHIP
                if still_live:
                    print(f"[ERROR] OptiDemand is already running ({', '.join(still_live)}). Stop it before restarting.")
                    return EXIT_PORT

            # Reject legacy raw .pid files rather than silently replacing/killing them.
            for legacy in ("api.pid", "ui.pid"):
                if (run_dir / legacy).exists():
                    print(f"[ERROR] Legacy raw PID file {legacy} exists; remove after confirming no stray process owns it.")
                    return EXIT_OWNERSHIP

            for label, port in (("API", api_port), ("UI", ui_port)):
                owner = _port_listening_pid(host, port)
                if owner is not None:
                    detail = f" (PID {owner})" if owner > 0 else ""
                    print(f"[ERROR] Port {port} ({label}) is unavailable{detail}. Choose another port.")
                    return EXIT_PORT

            launch_id = str(uuid.uuid4())
            created_utc = _now_utc_iso()
            meta: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "application": APP_NAME,
                "launch_id": launch_id,
                "project_root": str(root.resolve()),
                "created_at_utc": created_utc,
                "state": "starting",
                "services": {},
            }
            _atomic_write_json(lifecycle_path, meta)

            spawned_handles: list[tuple[str, Any]] = []
            api_out = open(run_dir / "api.out.log", "ab")
            api_err = open(run_dir / "api.err.log", "ab")
            ui_out = open(run_dir / "ui.out.log", "ab")
            ui_err = open(run_dir / "ui.err.log", "ab")
            creation_flags = (_CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW) if os.name == "nt" else 0
            try:
                api_argv = [
                    str(py_exe),
                    "-m",
                    "uvicorn",
                    "optidemand.api.main:app",
                    "--host",
                    host,
                    "--port",
                    str(api_port),
                ]
                api_proc = subprocess.Popen(
                    api_argv,
                    cwd=str(root),
                    stdout=api_out,
                    stderr=api_err,
                    creationflags=creation_flags,
                )
                api_info = inspect_process_handle(api_proc.pid, need_terminate=True)
                if not api_info or api_info.get("error") or not api_info.get("handle"):
                    raise RuntimeError(f"Could not capture API process handle: {api_info}")
                spawned_handles.append(("api", api_info["handle"]))
                meta["services"]["api"] = {
                    "role": "api",
                    "pid": int(api_proc.pid),
                    "creation_time_filetime": api_info["creation_time_filetime"],
                    "executable": api_info["executable"] or str(py_exe),
                    "command_line_sha256": _cmdline_digest(api_argv),
                    "working_directory": str(root.resolve()),
                    "host": host,
                    "port": int(api_port),
                    "listener_pid": int(api_proc.pid),
                    "listener_creation_time_filetime": api_info["creation_time_filetime"],
                    "readiness_path": "/api/v1/ready",
                }
                _atomic_write_json(lifecycle_path, meta)

                ui_env = os.environ.copy()
                ui_env["VITE_API_TARGET"] = f"http://{host}:{api_port}"
                ui_argv = [
                    str(node_exe),
                    str(vite_js),
                    "preview",
                    "--host",
                    host,
                    "--port",
                    str(ui_port),
                    "--strictPort",
                ]
                ui_proc = subprocess.Popen(
                    ui_argv,
                    cwd=str(fe_dir),
                    env=ui_env,
                    stdout=ui_out,
                    stderr=ui_err,
                    creationflags=creation_flags,
                )
                ui_info = inspect_process_handle(ui_proc.pid, need_terminate=True)
                if not ui_info or ui_info.get("error") or not ui_info.get("handle"):
                    raise RuntimeError(f"Could not capture UI process handle: {ui_info}")
                spawned_handles.append(("ui", ui_info["handle"]))
                meta["services"]["ui"] = {
                    "role": "ui",
                    "pid": int(ui_proc.pid),
                    "creation_time_filetime": ui_info["creation_time_filetime"],
                    "executable": ui_info["executable"] or str(node_exe),
                    "command_line_sha256": _cmdline_digest(ui_argv),
                    "working_directory": str(fe_dir.resolve()),
                    "host": host,
                    "port": int(ui_port),
                    "listener_pid": int(ui_proc.pid),
                    "listener_creation_time_filetime": ui_info["creation_time_filetime"],
                    "readiness_path": "/",
                }
                _atomic_write_json(lifecycle_path, meta)

                ok_api, msg_api = _wait_for_api_ready(host, api_port)
                if not ok_api:
                    print(f"[ERROR] {msg_api}")
                    fails = _rollback_handles(spawned_handles)
                    meta["state"] = "partial_failure"
                    _atomic_write_json(lifecycle_path, meta)
                    return EXIT_CLEANUP if fails else EXIT_READY

                ok_ui, msg_ui = _wait_for_ui_ready(host, ui_port)
                if not ok_ui:
                    print(f"[ERROR] {msg_ui}")
                    fails = _rollback_handles(spawned_handles)
                    meta["state"] = "partial_failure"
                    _atomic_write_json(lifecycle_path, meta)
                    return EXIT_CLEANUP if fails else EXIT_READY

                # Record verified listener identity (supports legitimate child listener if spawned).
                for role, port in (("api", api_port), ("ui", ui_port)):
                    l_pid = _port_listening_pid(host, port)
                    if l_pid is not None and l_pid > 0:
                        l_info = inspect_process_handle(l_pid, need_terminate=False)
                        if l_info and not l_info.get("error"):
                            meta["services"][role]["listener_pid"] = int(l_pid)
                            meta["services"][role]["listener_creation_time_filetime"] = l_info["creation_time_filetime"]
                            _close_handle(l_info["handle"])

                meta["state"] = "running"
                _atomic_write_json(lifecycle_path, meta)
                for _, h in spawned_handles:
                    _close_handle(h)
                spawned_handles.clear()
            except Exception as exc:
                print(f"[ERROR] Startup failed: {exc}")
                fails = _rollback_handles(spawned_handles)
                meta["state"] = "partial_failure"
                _atomic_write_json(lifecycle_path, meta)
                return EXIT_CLEANUP if fails else EXIT_READY
            finally:
                for fh in (api_out, api_err, ui_out, ui_err):
                    fh.close()

        print("[OK] OptiDemand is live!")
        print(f"     UI:   http://{host}:{ui_port}/")
        print(f"     API:  http://{host}:{api_port}/docs")
        print("     Stop: Stop-OptiDemand.cmd")
        if not no_browser and os.name == "nt":
            os.startfile(f"http://{host}:{ui_port}/")  # type: ignore[attr-defined]
        return EXIT_OK
    except RuntimeError as exc:
        if "Lifecycle lock" in str(exc):
            print(f"[ERROR] {exc}")
            return EXIT_LOCK
        raise


def cmd_stop(root: Path) -> int:
    run_dir = root / ".optidemand_run"
    lifecycle_path = run_dir / "lifecycle.json"

    try:
        with _lifecycle_lock(run_dir):
            # Refuse legacy raw PID files (unsafe — never kill by raw PID!).
            for legacy in ("api.pid", "ui.pid"):
                if (run_dir / legacy).exists():
                    print(
                        f"[ERROR] Legacy raw PID file {legacy} detected with no ownership metadata. "
                        "Refusing termination to prevent killing unrelated processes."
                    )
                    return EXIT_OWNERSHIP

            if not lifecycle_path.exists():
                print("[OK] No OptiDemand lifecycle metadata found; nothing owned to stop.")
                return EXIT_OK

            try:
                meta = json.loads(lifecycle_path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[ERROR] Corrupt lifecycle.json ({exc}). Preserving file and refusing termination.")
                return EXIT_OWNERSHIP

            ok, reason = validate_lifecycle_record(meta, root)
            if not ok:
                print(f"[ERROR] Invalid lifecycle.json ({reason}). Preserving file and refusing termination.")
                return EXIT_OWNERSHIP

            meta["state"] = "stopping"
            _atomic_write_json(lifecycle_path, meta)

            remaining: dict[str, Any] = {}
            ownership_err = False
            for role, rec in meta["services"].items():
                st, handle, msg = _verify_live_ownership(rec, need_terminate=True)
                if st == "exited":
                    print(f"[INFO] {role}: already stopped ({msg})")
                    continue
                if st == "mismatch":
                    print(f"[ERROR] {role}: ownership check FAILED ({msg}). Refusing termination!")
                    remaining[role] = rec
                    ownership_err = True
                    continue
                # Verified match: terminate strictly via the verified open handle.
                stopped = _terminate_verified_handle(handle, grace_sec=5.0)
                _close_handle(handle)
                if stopped:
                    print(f"[INFO] {role}: stopped verified PID {rec['pid']}.")
                else:
                    print(f"[ERROR] {role}: failed to confirm shutdown of PID {rec['pid']}.")
                    remaining[role] = rec

            if remaining:
                meta["services"] = remaining
                meta["state"] = "partial_failure"
                _atomic_write_json(lifecycle_path, meta)
                return EXIT_OWNERSHIP if ownership_err else EXIT_CLEANUP

            lifecycle_path.unlink(missing_ok=True)
            print("[OK] All verified OptiDemand launcher processes stopped cleanly.")
            return EXIT_OK
    except RuntimeError as exc:
        if "Lifecycle lock" in str(exc):
            print(f"[ERROR] {exc}")
            return EXIT_LOCK
        raise


def cmd_status(root: Path) -> int:
    lifecycle_path = root / ".optidemand_run" / "lifecycle.json"
    if not lifecycle_path.exists():
        print(json.dumps({"state": "stopped", "services": {}}, indent=2))
        return EXIT_OK
    try:
        meta = json.loads(lifecycle_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(json.dumps({"state": "corrupt", "error": str(exc)}, indent=2))
        return EXIT_OWNERSHIP
    ok, reason = validate_lifecycle_record(meta, root)
    if not ok:
        print(json.dumps({"state": "invalid", "error": reason}, indent=2))
        return EXIT_OWNERSHIP
    report: dict[str, Any] = {"state": meta["state"], "launch_id": meta["launch_id"], "services": {}}
    mismatch = False
    for role, rec in meta["services"].items():
        st, handle, msg = _verify_live_ownership(rec, need_terminate=False)
        if handle:
            _close_handle(handle)
        report["services"][role] = {"pid": rec["pid"], "port": rec["port"], "status": st, "detail": msg}
        if st == "mismatch":
            mismatch = True
    print(json.dumps(report, indent=2))
    return EXIT_OWNERSHIP if mismatch else EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OptiDemand safe local lifecycle manager")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_setup = sub.add_parser("setup")
    p_setup.add_argument("--no-ml", action="store_true")
    p_setup.add_argument("--with-dev", action="store_true")

    p_start = sub.add_parser("start")
    p_start.add_argument("--api-port", type=int, default=int(os.environ.get("OPTIDEMAND_API_PORT", "8000")))
    p_start.add_argument("--ui-port", type=int, default=int(os.environ.get("OPTIDEMAND_UI_PORT", "5173")))
    p_start.add_argument("--no-browser", action="store_true", default=os.environ.get("OPTIDEMAND_NO_BROWSER") == "1")

    sub.add_parser("stop")
    sub.add_parser("status")

    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.cmd == "setup":
        return cmd_setup(root, with_ml=not args.no_ml, with_dev=args.with_dev)
    if args.cmd == "start":
        return cmd_start(root, api_port=args.api_port, ui_port=args.ui_port, no_browser=args.no_browser)
    if args.cmd == "stop":
        return cmd_stop(root)
    return cmd_status(root)


if __name__ == "__main__":
    raise SystemExit(main())
