"""Uvicorn ASGI entrypoint (`uvicorn optidemand.api.main:app --host 127.0.0.1 --port 8000`)."""

from __future__ import annotations

from optidemand.api.app import create_app

app = create_app()
