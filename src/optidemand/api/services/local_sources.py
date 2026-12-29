"""Local dataset source discovery, custom path registration, and live path health checker.

Discovers `.csv` / `.parquet` files inside `settings.local_datasets_dir` (default `data/external_test/`)
and tracks any additional user-registered file paths in `storage_dir/local_sources.json` (per owner).
Never deletes user files on disk and never silently hides moved/missing/oversized paths.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from optidemand.api.errors import APIError
from optidemand.api.schemas.datasets import ColumnMapping

ALLOWED_EXTS = frozenset({".csv", ".parquet"})
_DISPLAY_MAP: dict[str, tuple[str, dict[str, str], str]] = {
    "superstore_sales.csv": (
        "Superstore Sales",
        {
            "date": "Order Date",
            "store_id": "Region",
            "item_id": "Product ID",
            "quantity": "Quantity",
            "category": "Category",
            "region": "Region",
        },
        "US Superstore retail orders (~9,994 rows, 5,298 Region × Product series).",
    ),
    "store_item_demand_train.csv": (
        "Store Item Demand (Full 913k)",
        {"date": "date", "store_id": "store", "item_id": "item", "quantity": "sales"},
        "Full 10-store × 50-item × 5-year daily dataset (exceeds 500k upload row cap; use 2-store slice for direct UI import).",
    ),
    "store_item_2stores.csv": (
        "Store Item Demand (2 Stores)",
        {"date": "date", "store_id": "store", "item_id": "item", "quantity": "sales"},
        "2-store slice of Store Item Demand (182,600 rows, 100 SKUs × 1,826 days — LightGBM ready).",
    ),
    "online_retail_uci.csv": (
        "UCI Online Retail (Full 541k)",
        {
            "date": "InvoiceDate",
            "store_id": "Country",
            "item_id": "StockCode",
            "quantity": "Quantity",
            "price": "UnitPrice",
        },
        "Full UCI UK non-store retail invoices (exceeds 500k row cap; use 50k slice for direct UI import).",
    ),
    "online_retail_50k.csv": (
        "UCI Online Retail (50k Raw Timestamps)",
        {
            "date": "InvoiceDate",
            "store_id": "Country",
            "item_id": "StockCode",
            "quantity": "Quantity",
            "price": "UnitPrice",
        },
        "First 50,000 raw UCI invoice lines with timestamps (M/D/YYYY H:MM), negative returns & blanks.",
    ),
    "online_retail_50k_iso.csv": (
        "UCI Online Retail (50k ISO)",
        {
            "date": "InvoiceDate",
            "store_id": "Country",
            "item_id": "StockCode",
            "quantity": "Quantity",
            "price": "UnitPrice",
        },
        "First 50,000 UCI invoice lines with ISO YYYY-MM-DD dates (returns dropped on ingest).",
    ),
}


def _slug_id(prefix: str, path_str: str) -> str:
    norm = os.path.normcase(path_str)
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _registry_path(storage_dir: Path) -> Path:
    return storage_dir / "local_sources.json"


def _load_registry(storage_dir: Path) -> dict[str, list[dict[str, Any]]]:
    p = _registry_path(storage_dir)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_registry(storage_dir: Path, data: dict[str, list[dict[str, Any]]]) -> None:
    p = _registry_path(storage_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _fast_row_count(path: Path, ext: str, max_rows: int) -> int | None:
    """Count rows cheaply without loading the whole file into Pandas/RAM."""
    if ext == ".parquet":
        return int(pq.ParquetFile(path).metadata.num_rows)
    count = 0
    cap = max_rows + 2
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            count += chunk.count(b"\n")
            if count >= cap:
                return count
    return max(count - 1, 0) if count > 0 else 0


def _pretty_name(path: Path) -> str:
    preset = _DISPLAY_MAP.get(path.name.lower())
    if preset:
        return preset[0]
    stem = re.sub(r"[_\-]+", " ", path.stem).strip()
    return stem.title() if stem else path.name


def check_local_source(
    source_id: str,
    name: str,
    raw_path_str: str,
    *,
    origin: str,
    suggested_mapping: dict[str, str] | None = None,
    description: str | None = None,
    max_rows: int = 500_000,
    max_upload_bytes: int = 50 * 1024 * 1024,
) -> dict[str, Any]:
    """Run live existence, readability, extension, size, and row-cap checks on a local path."""
    path = Path(raw_path_str)
    ext = path.suffix.lower()
    preset = _DISPLAY_MAP.get(path.name.lower())
    eff_mapping = suggested_mapping if suggested_mapping is not None else (preset[1] if preset else None)
    eff_desc = description if description is not None else (preset[2] if preset else None)

    base: dict[str, Any] = {
        "id": source_id,
        "name": name,
        "filename": path.name,
        "path": str(path),
        "origin": origin,  # "discovered" | "registered"
        "file_format": ext.lstrip(".") if ext in ALLOWED_EXTS else None,
        "exists": False,
        "size_bytes": None,
        "estimated_rows": None,
        "modified_at": None,
        "status": "missing",
        "error_message": None,
        "suggested_mapping": eff_mapping,
        "description": eff_desc,
        "importable": False,
    }

    try:
        if not path.exists():
            base["status"] = "missing"
            base["error_message"] = (
                f"File not found at '{path}'. It may have been moved, renamed, or deleted. "
                "Restore the file, update the path, or remove this source."
            )
            return base
        if not path.is_file():
            base["exists"] = True
            base["status"] = "invalid_format"
            base["error_message"] = f"Path '{path}' is not a regular file."
            return base
        if ext not in ALLOWED_EXTS:
            base["exists"] = True
            base["status"] = "invalid_format"
            base["error_message"] = f"Unsupported file extension '{ext or '(none)'}'. Only .csv and .parquet files are supported."
            return base

        st = path.stat()
        base["exists"] = True
        base["size_bytes"] = int(st.st_size)
        base["modified_at"] = datetime.fromtimestamp(st.st_mtime, tz=UTC).isoformat()

        if st.st_size == 0:
            base["status"] = "invalid_format"
            base["error_message"] = "File is empty (0 bytes)."
            return base

        est_rows = _fast_row_count(path, ext, max_rows)
        base["estimated_rows"] = est_rows
        if st.st_size > max_upload_bytes:
            base["status"] = "too_large"
            base["error_message"] = (
                f"File size ({st.st_size / (1024 * 1024):.1f} MB) exceeds the "
                f"{max_upload_bytes / (1024 * 1024):.0f} MB upload cap."
            )
            return base
        if est_rows is not None and est_rows > max_rows:
            base["status"] = "too_large"
            base["error_message"] = (
                f"File contains approximately >{max_rows:,} rows (limit: {max_rows:,} rows). "
                "Slice by store or date window before importing into the interactive workspace."
            )
            return base

        base["status"] = "ready"
        base["importable"] = True
        return base
    except PermissionError:
        base["status"] = "unreadable"
        base["error_message"] = f"Permission denied reading '{path}'."
        return base
    except Exception as exc:
        base["status"] = "unreadable"
        base["error_message"] = f"Failed to inspect '{path}': {exc}"
        return base


def list_local_sources(
    owner_id: str,
    local_dir: Path,
    storage_dir: Path,
    *,
    max_rows: int = 500_000,
    max_upload_bytes: int = 50 * 1024 * 1024,
) -> list[dict[str, Any]]:
    """Return auto-discovered files under `local_dir` + owner-registered external paths."""
    items: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    # 1. Auto-discover files inside configured local_datasets_dir (data/external_test/)
    if local_dir.exists() and local_dir.is_dir():
        for entry in sorted(local_dir.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_file() and entry.suffix.lower() in ALLOWED_EXTS:
                resolved = str(entry.resolve())
                seen_paths.add(os.path.normcase(resolved))
                items.append(
                    check_local_source(
                        _slug_id("loc", resolved),
                        _pretty_name(entry),
                        resolved,
                        origin="discovered",
                        max_rows=max_rows,
                        max_upload_bytes=max_upload_bytes,
                    )
                )

    # 2. User-registered custom paths (preserved even when missing/moved so errors surface!)
    reg = _load_registry(storage_dir).get(owner_id, [])
    for rec in reg:
        raw_p = str(rec.get("path", ""))
        norm_p = os.path.normcase(raw_p)
        if norm_p in seen_paths:
            continue
        seen_paths.add(norm_p)
        items.append(
            check_local_source(
                str(rec.get("id") or _slug_id("reg", raw_p)),
                str(rec.get("name") or _pretty_name(Path(raw_p))),
                raw_p,
                origin="registered",
                suggested_mapping=rec.get("suggested_mapping"),
                description=rec.get("description"),
                max_rows=max_rows,
                max_upload_bytes=max_upload_bytes,
            )
        )
    return items


def register_local_source(
    owner_id: str,
    storage_dir: Path,
    local_dir: Path,
    *,
    raw_path: str,
    name: str | None,
    suggested_mapping: dict[str, str] | None,
    is_local_dev: bool,
    max_rows: int = 500_000,
    max_upload_bytes: int = 50 * 1024 * 1024,
) -> dict[str, Any]:
    """Validate and register an arbitrary local CSV/Parquet file path (dev/loopback only)."""
    clean = raw_path.strip().strip('"').strip("'")
    if not clean or "\x00" in clean:
        raise APIError(400, "invalid_path", "File path cannot be empty or contain NUL bytes.")
    p = Path(clean)
    if not p.is_absolute():
        raise APIError(
            400,
            "relative_path_rejected",
            f"Please provide a full absolute file path (received '{clean}').",
        )
    resolved = p.resolve()
    if not is_local_dev:
        try:
            resolved.relative_to(local_dir.resolve())
        except ValueError as exc:
            raise APIError(
                403,
                "path_outside_allowed_dir",
                "Registering arbitrary filesystem paths outside local_datasets_dir is disabled outside development mode.",
            ) from exc

    checked = check_local_source(
        _slug_id("reg", str(resolved)),
        (name or "").strip() or _pretty_name(resolved),
        str(resolved),
        origin="registered",
        suggested_mapping=suggested_mapping,
        max_rows=max_rows,
        max_upload_bytes=max_upload_bytes,
    )
    if checked["status"] in ("invalid_format", "unreadable"):
        raise APIError(
            400,
            "invalid_local_file",
            checked["error_message"] or "Invalid local dataset file.",
            {"path": str(resolved)},
        )
    if not checked["exists"]:
        raise APIError(
            404,
            "local_file_missing",
            checked["error_message"] or f"File not found at '{resolved}'.",
            {"path": str(resolved)},
        )

    reg_all = _load_registry(storage_dir)
    owner_list = [r for r in reg_all.get(owner_id, []) if os.path.normcase(str(r.get("path", ""))) != os.path.normcase(str(resolved))]
    owner_list.append(
        {
            "id": checked["id"],
            "name": checked["name"],
            "path": str(resolved),
            "suggested_mapping": checked["suggested_mapping"],
            "description": checked["description"],
        }
    )
    reg_all[owner_id] = owner_list
    _save_registry(storage_dir, reg_all)
    return checked


def unregister_local_source(owner_id: str, storage_dir: Path, source_id: str) -> None:
    reg_all = _load_registry(storage_dir)
    cur = reg_all.get(owner_id, [])
    nxt = [r for r in cur if str(r.get("id")) != source_id]
    if len(nxt) == len(cur):
        raise APIError(
            404,
            "local_source_not_found",
            f"Registered local source '{source_id}' not found (auto-discovered files in data/external_test/ cannot be unregistered here).",
        )
    reg_all[owner_id] = nxt
    _save_registry(storage_dir, reg_all)


def resolve_source_for_import(
    owner_id: str,
    local_dir: Path,
    storage_dir: Path,
    source_id: str,
    *,
    max_rows: int = 500_000,
    max_upload_bytes: int = 50 * 1024 * 1024,
) -> tuple[dict[str, Any], ColumnMapping, set[str]]:
    sources = list_local_sources(
        owner_id, local_dir, storage_dir, max_rows=max_rows, max_upload_bytes=max_upload_bytes
    )
    src = next((s for s in sources if s["id"] == source_id), None)
    if src is None:
        raise APIError(404, "local_source_not_found", f"Local dataset source '{source_id}' not found.")
    if not src["exists"]:
        raise APIError(404, "local_file_missing", src["error_message"] or "Local file is missing.")
    if src["status"] == "too_large":
        raise APIError(413, "local_file_too_large", src["error_message"] or "Local file exceeds size/row limits.")
    if src["status"] != "ready":
        raise APIError(400, "invalid_local_file", src["error_message"] or "Local file is not ready to import.")
    raw_map = src.get("suggested_mapping") or {}
    if raw_map:
        cm = ColumnMapping.model_validate(raw_map)
        return src, cm, set(cm.model_fields_set)
    return src, ColumnMapping(), set()
