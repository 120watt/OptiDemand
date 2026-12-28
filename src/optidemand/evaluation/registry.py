"""Lightweight local experiment registry and historical-replay monitoring/drift detection."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def current_git_commit(repo_root: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


@dataclass
class ExperimentRecord:
    experiment_id: str
    phase: str
    model_name: str
    strategy: str
    objective: str
    horizon_scope: str
    dataset_scope: str
    dataset_checksum: str
    git_commit: str
    random_seed: int
    feature_count: int
    training_rows: int
    validation_rows: int
    training_duration_sec: float
    peak_rss_mb: float
    artifact_path: str
    artifact_size_mb: float
    metrics: dict[str, Any]
    params: dict[str, Any] = field(default_factory=dict)
    status: str = "candidate"  # candidate | champion | rejected
    notes: str = ""
    recorded_at_utc: str = ""

    def __post_init__(self) -> None:
        if not self.recorded_at_utc:
            self.recorded_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ExperimentRegistry:
    """Append-only JSONL local experiment tracker with champion/challenger summary."""

    def __init__(self, registry_path: Path) -> None:
        self.path = registry_path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: ExperimentRecord) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record)) + "\n")

    def load_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def write_summary_json(self, out_path: Path) -> None:
        records = self.load_all()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute PSI measuring distribution shift between reference and replay windows."""
    e = np.asarray(expected, dtype=np.float64)
    a = np.asarray(actual, dtype=np.float64)
    e = e[np.isfinite(e)]
    a = a[np.isfinite(a)]
    if e.size == 0 or a.size == 0:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(e, quantiles))
    if edges.size < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_cnt, _ = np.histogram(e, bins=edges)
    a_cnt, _ = np.histogram(a, bins=edges)
    e_pct = np.clip(e_cnt / e_cnt.sum(), 1e-6, 1.0)
    a_pct = np.clip(a_cnt / a_cnt.sum(), 1e-6, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def build_historical_replay_monitoring(
    fold_metrics: list[dict[str, Any]],
    ref_preds: np.ndarray,
    replay_preds_by_fold: dict[str, np.ndarray],
    ref_features: dict[str, np.ndarray],
    replay_features_by_fold: dict[str, dict[str, np.ndarray]],
    coverage_by_fold: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Historical replay-based drift diagnostics (NOT live production monitoring)."""
    fold_drift: list[dict[str, Any]] = []
    for fm in fold_metrics:
        fname = fm["fold"]
        pred_psi = population_stability_index(ref_preds, replay_preds_by_fold[fname])
        feat_psi = {
            col: round(
                population_stability_index(ref_features[col], replay_features_by_fold[fname][col]),
                5,
            )
            for col in ref_features
            if col in replay_features_by_fold[fname]
        }
        entry = {
            "fold": fname,
            "val_start_d": fm["val_start_d"],
            "val_end_d": fm["val_end_d"],
            "wmape": fm.get("wmape"),
            "rmse": fm.get("rmse"),
            "wrmsse": fm.get("wrmsse"),
            "bias": fm.get("bias"),
            "pct_bias": fm.get("pct_bias"),
            "prediction_psi_vs_fold1": round(pred_psi, 5),
            "feature_psi_vs_fold1": feat_psi,
        }
        if coverage_by_fold and fname in coverage_by_fold:
            entry["p10_p90_coverage"] = round(coverage_by_fold[fname], 5)
        fold_drift.append(entry)

    wmapes = [f["wmape"] for f in fold_drift if f.get("wmape") is not None]
    return {
        "mode": "historical_replay_only",
        "disclosure": (
            "Computed strictly via chronological historical replay across rolling-origin folds "
            "(fold_1..fold_4, d_1802..d_1913). This is NOT live production monitoring."
        ),
        "reference_fold": fold_drift[0]["fold"] if fold_drift else None,
        "wmape_drift_range": round(max(wmapes) - min(wmapes), 5) if wmapes else None,
        "folds": fold_drift,
    }
