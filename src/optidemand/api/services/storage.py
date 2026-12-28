"""Safe isolated workspace file storage with path-traversal guards & SHA-256 integrity.

NO pickle serialization or loading is permitted anywhere in this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from optidemand.api.errors import APIError
from optidemand.api.security import validate_safe_id


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class IsolatedStorage:
    """Owner-isolated filesystem storage rooted at ``base_dir`` (physically separate from M5)."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir.resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def resolve_safe(self, relpath: str) -> Path:
        if not relpath or relpath.startswith(("/", "\\")) or ":" in relpath:
            raise APIError(400, "invalid_path", "Unsafe relative storage path.")
        candidate = (self.base_dir / relpath).resolve()
        try:
            candidate.relative_to(self.base_dir)
        except ValueError as exc:
            raise APIError(400, "path_traversal", "Path escapes isolated storage directory.") from exc
        return candidate

    def relpath(self, path: Path) -> str:
        return path.resolve().relative_to(self.base_dir).as_posix()

    def dataset_version_dir(self, owner_id: str, dataset_id: str, version: int) -> Path:
        o = validate_safe_id(owner_id, "owner_id")
        d = validate_safe_id(dataset_id, "dataset_id")
        if version < 1:
            raise APIError(400, "invalid_version", "Dataset version must be >= 1.")
        p = (self.base_dir / "owners" / o / "datasets" / d / f"v{int(version)}").resolve()
        p.relative_to(self.base_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def dataset_root_dir(self, owner_id: str, dataset_id: str) -> Path:
        o = validate_safe_id(owner_id, "owner_id")
        d = validate_safe_id(dataset_id, "dataset_id")
        p = (self.base_dir / "owners" / o / "datasets" / d).resolve()
        p.relative_to(self.base_dir)
        return p

    def job_dir(self, owner_id: str, job_id: str) -> Path:
        o = validate_safe_id(owner_id, "owner_id")
        j = validate_safe_id(job_id, "job_id")
        p = (self.base_dir / "owners" / o / "jobs" / j).resolve()
        p.relative_to(self.base_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def write_json_atomic(self, target: Path, payload: dict[str, Any]) -> str:
        target.resolve().relative_to(self.base_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + f".{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return sha256_file(target)

    def read_json_verified(self, relpath: str, expected_sha256: str | None = None) -> dict[str, Any]:
        p = self.resolve_safe(relpath)
        if not p.exists():
            raise APIError(404, "artifact_missing", f"Artifact not found: {p.name}")
        if expected_sha256:
            actual = sha256_file(p)
            if actual != expected_sha256:
                raise APIError(409, "artifact_integrity_error", "Artifact SHA-256 verification failed.")
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise APIError(500, "artifact_corrupt", "Expected JSON object in artifact.")
        return data

    def verify_sha256(self, relpath: str, expected_sha256: str) -> bool:
        try:
            p = self.resolve_safe(relpath)
            return p.exists() and sha256_file(p) == expected_sha256
        except APIError:
            return False

    def delete_dataset_dir(self, owner_id: str, dataset_id: str) -> None:
        root = self.dataset_root_dir(owner_id, dataset_id)
        if root.exists():
            shutil.rmtree(root, ignore_errors=False)
