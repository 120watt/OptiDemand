"""Structured logging configuration and repository path helpers."""

from __future__ import annotations

import logging
import os
from pathlib import Path


def get_project_root() -> Path:
    """Resolve the OptiDemand repository root without hardcoded machine paths."""
    env_root = os.environ.get("OPTIDEMAND_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[3]


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Configure consistent structured console (and optional file) logging."""
    logger = logging.getLogger("optidemand")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger
