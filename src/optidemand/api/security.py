"""Authentication, owner isolation, identifier safety, and CSV formula neutralization."""

from __future__ import annotations

import hmac
import ipaddress
import re
from typing import Any

from fastapi import Header, Request

from optidemand.api.errors import APIError

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
_WIN_RESERVED = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
_FORMULA_CHARS = ("=", "+", "-", "@")


def validate_safe_id(value: str, label: str = "identifier") -> str:
    """Validate identifier against traversal, odd chars, and Windows reserved device names."""
    if not value or not _SAFE_ID_RE.match(value):
        raise APIError(400, "invalid_identifier", f"Invalid {label}: must match ^[a-zA-Z0-9][a-zA-Z0-9_-]{{0,63}}$.")
    if value.upper() in _WIN_RESERVED:
        raise APIError(400, "invalid_identifier", f"Reserved identifier not allowed for {label}.")
    return value


def sanitize_filename(filename: str) -> str:
    """Strip directory components and risky characters for Content-Disposition / logging."""
    base = filename.replace("\\", "/").split("/")[-1].strip()
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", base)[:180]
    if not clean or clean in (".", ".."):
        return "upload"
    stem = clean.split(".")[0].upper()
    if stem in _WIN_RESERVED:
        clean = f"file_{clean}"
    return clean


def resolve_owner(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_owner_id: str | None = Header(default=None, alias="X-Owner-Id"),
) -> str:
    """Resolve authoritative owner_id.

    Security rule (Review 015 H1):
      - When API keys are configured, owner_id is derived EXCLUSIVELY from the matched API key
        using constant-time comparison; client-supplied X-Owner-Id is ignored (or rejected if
        contradicting the key's owner).
      - Unauthenticated mode is allowed ONLY when explicitly enabled for localhost dev.
    """
    settings = request.app.state.settings
    key_map: dict[str, str] = settings.parsed_api_key_map()

    if key_map:
        if not x_api_key:
            raise APIError(401, "unauthorized", "Missing X-API-Key header.")
        matched_owner: str | None = None
        for secret_key, mapped_owner in key_map.items():
            if hmac.compare_digest(x_api_key.encode("utf-8"), secret_key.encode("utf-8")):
                matched_owner = mapped_owner
        if matched_owner is None:
            raise APIError(401, "unauthorized", "Invalid X-API-Key.")
        if x_owner_id and x_owner_id != matched_owner:
            raise APIError(403, "forbidden", "X-Owner-Id does not match authenticated credential.")
        return validate_safe_id(matched_owner, "owner_id")

    if not settings.allow_unauthenticated_local or not settings.is_local_dev_env:
        raise APIError(401, "unauthorized", "Authentication is required.")

    client_host = request.client.host if request.client else ""
    allowed_hosts = {"127.0.0.1", "::1", "localhost"}
    if settings.environment.lower() == "test":
        allowed_hosts.add("testclient")
    if client_host not in allowed_hosts:
        private_proxy_ok = False
        if settings.container_mode and settings.allow_private_proxy_in_dev:
            try:
                addr = ipaddress.ip_address(client_host)
                if getattr(addr, "ipv4_mapped", None) is not None:
                    addr = addr.ipv4_mapped
                private_proxy_ok = addr.is_private and not (
                    addr.is_global or addr.is_unspecified or addr.is_multicast or addr.is_reserved
                )
            except ValueError:
                private_proxy_ok = False
        if not private_proxy_ok:
            raise APIError(403, "forbidden", "Unauthenticated access is restricted to loopback addresses.")

    if x_owner_id and settings.allow_owner_header_in_dev:
        return validate_safe_id(x_owner_id, "owner_id")
    return "local"


def neutralize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection in string cells while keeping numeric values numeric."""
    if not isinstance(value, str):
        return value
    stripped = value.lstrip(" \t\r\n")
    if stripped and stripped[0] in _FORMULA_CHARS:
        return "'" + value
    if value.startswith(("\t", "\r")):
        return "'" + value
    return value
