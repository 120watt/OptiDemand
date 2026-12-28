"""Unified API error hierarchy and FastAPI exception handlers."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from optidemand.api.logging import request_id_var

logger = logging.getLogger("optidemand.api.errors")


class APIError(Exception):
    """Application-level structured HTTP error."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = code
        self.message = message
        self.details = details


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: Any = None,
) -> JSONResponse:
    rid = request_id_var.get()
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": rid,
                "details": details,
            }
        },
        headers={"X-Request-ID": rid} if rid and rid != "-" else None,
    )


_FIELD_HINTS: dict[str, str] = {
    "min_fill_rate": "Did you mean 'min_fill_rate_pct' (percentage 0-100, e.g. 95.0 for 95%)?",
    "target_fill_rate_pct": "Did you mean 'target_fill_rate' inside params (decimal strictly between 0.05 and 0.999, e.g. 0.95)?",
    "target_service_level_pct": "Did you mean 'target_service_level' inside params (decimal strictly between 0.05 and 0.999, e.g. 0.90)?",
    "horizon": "Did you mean 'horizon_days' (integer 1-28)?",
    "lead_time": "Did you mean 'lead_time_days' inside params (integer 0-21)?",
    "review_period": "Did you mean 'review_period_days' inside params (integer 1-14)?",
    "capacity": "Did you mean 'total_capacity' (units >= 0) or 'params.max_storage_capacity'?",
    "fill_rate": "Use 'min_fill_rate_pct' (0-100%) on optimize or 'params.target_fill_rate' (0.05-0.999 decimal) on recommend.",
}


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def _handle_api_error(_: Request, exc: APIError) -> JSONResponse:
        return _error_response(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(HTTPException)
    async def _handle_http_exc(_: Request, exc: HTTPException) -> JSONResponse:
        msg = exc.detail if isinstance(exc.detail, str) else "Request failed."
        det = None if isinstance(exc.detail, str) else exc.detail
        return _error_response(exc.status_code, f"http_{exc.status_code}", msg, det)

    @app.exception_handler(RequestValidationError)
    async def _handle_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        clean_errors: list[dict[str, Any]] = []
        hints: list[str] = []
        for err in exc.errors():
            loc = [str(x) for x in err.get("loc", ())]
            etype = str(err.get("type", ""))
            msg = str(err.get("msg", ""))
            entry: dict[str, Any] = {"loc": loc, "msg": msg, "type": etype}
            if etype == "extra_forbidden" and loc:
                bad_key = loc[-1]
                hint = _FIELD_HINTS.get(bad_key)
                if hint:
                    entry["hint"] = hint
                    hints.append(hint)
                else:
                    entry["hint"] = f"Remove unknown field '{bad_key}'. Check OpenAPI schema (/openapi.json) for accepted fields."
            clean_errors.append(entry)
        top_msg = (
            f"Request validation failed: {hints[0]}"
            if hints
            else "Request validation failed. Inspect error.details for invalid/unknown fields and expected units."
        )
        return _error_response(422, "validation_error", top_msg, clean_errors)

    @app.exception_handler(Exception)
    async def _handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception: %s", exc)
        return _error_response(500, "internal_error", "An internal server error occurred.")
