"""FastAPI application factory wiring middleware, DB migrations, job dispatcher, and /api/v1 routers."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from optidemand.api.db.session import (
    create_db_engine,
    create_session_factory,
    run_alembic_migrations,
)
from optidemand.api.errors import register_exception_handlers
from optidemand.api.logging import configure_api_logging, request_id_var
from optidemand.api.routers import datasets, forecasting, health, inventory, jobs
from optidemand.api.services.jobs import JobDispatcher
from optidemand.api.services.storage import IsolatedStorage
from optidemand.api.settings import APISettings, get_settings

logger = logging.getLogger("optidemand.api.http")


def create_app(settings: APISettings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    cfg.validate_security_posture()
    cfg.ensure_directories()
    configure_api_logging(cfg.log_level)

    engine = create_db_engine(cfg.database_url)
    session_factory = create_session_factory(engine)
    storage = IsolatedStorage(cfg.storage_dir)
    dispatcher = JobDispatcher(engine, cfg, storage)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.auto_migrate:
            run_alembic_migrations(
                engine,
                "head",
                alembic_ini=cfg.alembic_ini_path,
                script_location=cfg.alembic_script_dir,
            )
        dispatcher.start()
        try:
            yield
        finally:
            dispatcher.stop()
            engine.dispose()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Production-oriented REST API for retail demand forecasting, probabilistic uncertainty, "
            "inventory optimization, and persistent background job orchestration. "
            "Customer-uploaded datasets are isolated strictly from official read-only M5 benchmarks."
        ),
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.storage = storage
    app.state.dispatcher = dispatcher

    @app.middleware("http")
    async def _request_context_and_limits(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = rid
            response.headers.setdefault("X-Content-Type-Options", "nosniff")
            logger.info(
                "http_request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            )
            return response
        finally:
            request_id_var.reset(token)

    class _BodyTooLargeError(Exception):
        pass

    class _MaxBodyBytesMiddleware:
        """Pure ASGI middleware enforcing cumulative received bytes even without Content-Length (Review 017/018)."""

        def __init__(self, asgi_app, max_bytes: int) -> None:
            self.asgi_app = asgi_app
            self.max_bytes = int(max_bytes)

        async def __call__(self, scope, receive, send) -> None:
            if scope["type"] != "http":
                await self.asgi_app(scope, receive, send)
                return
            received = 0
            raw_headers = list(scope.get("headers") or [])
            headers = dict(raw_headers)
            raw_rid = headers.get(b"x-request-id")
            if raw_rid:
                rid = raw_rid.decode("latin-1")
            else:
                rid = uuid.uuid4().hex
                raw_headers.append((b"x-request-id", rid.encode("latin-1")))
                scope = {**scope, "headers": raw_headers}

            def _make_413() -> JSONResponse:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "code": "payload_too_large",
                            "message": f"Request body exceeds limit ({self.max_bytes} bytes).",
                            "request_id": rid,
                            "details": None,
                        }
                    },
                    headers={"X-Request-ID": rid},
                )

            cl = headers.get(b"content-length")
            if cl and cl.strip().isdigit() and int(cl.strip()) > self.max_bytes:
                await _make_413()(scope, receive, send)
                return

            exceeded = False
            sent_413 = False
            response_started = False

            async def _bounded_receive():
                nonlocal received, exceeded
                msg = await receive()
                if msg["type"] == "http.request":
                    received += len(msg.get("body", b""))
                    if received > self.max_bytes:
                        exceeded = True
                        raise _BodyTooLargeError()
                return msg

            async def _guarded_send(message):
                nonlocal sent_413, response_started
                if exceeded:
                    if not sent_413 and not response_started:
                        sent_413 = True
                        response_started = True
                        await _make_413()(scope, receive, send)
                    return
                if message["type"] == "http.response.start":
                    response_started = True
                await send(message)

            try:
                await self.asgi_app(scope, _bounded_receive, _guarded_send)
            except _BodyTooLargeError:
                if response_started and not sent_413:
                    # Headers already left; abort loudly rather than silently returning an incomplete 200.
                    raise
                if not sent_413 and not response_started:
                    sent_413 = True
                    response_started = True
                    await _make_413()(scope, receive, send)

    # LIFO middleware registration: CORSMiddleware MUST be added last so it wraps 413 responses too (Review 018 M).
    if cfg.max_request_body_bytes:
        app.add_middleware(_MaxBodyBytesMiddleware, max_bytes=cfg.max_request_body_bytes)
    if cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_credentials=cfg.cors_allow_credentials,
            allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "X-API-Key", "X-Owner-Id", "X-Request-ID", "Last-Event-ID"],
            expose_headers=["X-Request-ID"],
        )

    register_exception_handlers(app)

    prefix = "/api/v1"
    app.include_router(health.router, prefix=prefix)
    app.include_router(datasets.router, prefix=prefix)
    app.include_router(forecasting.router, prefix=prefix)
    app.include_router(inventory.router, prefix=prefix)
    app.include_router(jobs.router, prefix=prefix)

    # Enrich OpenAPI schema with typed per-job payload contracts (Review 021 M7)
    def _custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema
        from fastapi.openapi.utils import get_openapi

        from optidemand.api.schemas.jobs import _PAYLOAD_MODELS

        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        defs = schema.setdefault("components", {}).setdefault("schemas", {})
        branch_refs: list[dict[str, str]] = []
        disc_mapping: dict[str, str] = {}
        for jtype, mcls in _PAYLOAD_MODELS.items():
            payload_name = f"JobPayload_{jtype}"
            raw_m = mcls.model_json_schema(ref_template="#/components/schemas/{model}")
            nested = raw_m.pop("$defs", {})
            for nk, nv in nested.items():
                defs.setdefault(nk, nv)
            defs[payload_name] = raw_m

            branch_name = f"JobSubmit_{jtype}"
            defs[branch_name] = {
                "title": f"JobSubmitRequest ({jtype})",
                "type": "object",
                "additionalProperties": False,
                "required": ["job_type"],
                "properties": {
                    "job_type": {"type": "string", "const": jtype, "enum": [jtype]},
                    "dataset_id": {"anyOf": [{"type": "string", "maxLength": 64}, {"type": "null"}], "default": None},
                    "dataset_version": {"anyOf": [{"type": "integer", "minimum": 1}, {"type": "null"}], "default": None},
                    "payload": {"$ref": f"#/components/schemas/{payload_name}"},
                    "idempotency_key": {"anyOf": [{"type": "string", "minLength": 1, "maxLength": 128}, {"type": "null"}], "default": None},
                    "max_attempts": {"type": "integer", "minimum": 1, "maximum": 5, "default": 2},
                },
            }
            ref_path = f"#/components/schemas/{branch_name}"
            branch_refs.append({"$ref": ref_path})
            disc_mapping[jtype] = ref_path

        # Replace overlapping payload oneOf with an unambiguous request-level discriminated union (Review 022 M)
        defs["JobSubmitRequest"] = {
            "title": "JobSubmitRequest",
            "description": "Discriminated union pairing each job_type with its strict typed payload schema.",
            "oneOf": branch_refs,
            "discriminator": {
                "propertyName": "job_type",
                "mapping": disc_mapping,
            },
        }
        app.openapi_schema = schema
        return schema

    app.openapi = _custom_openapi  # type: ignore[method-assign]
    return app
