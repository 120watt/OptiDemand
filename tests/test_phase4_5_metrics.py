"""Unit tests for M5 metrics, WRMSSE 12-level coherence, quantile checks, and causal baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optidemand.evaluation.metrics import (
    M5HierarchicalEvaluator,
    enforce_non_negative_monotonic_quantiles,
    interval_coverage,
    interval_width,
    pinball_loss,
    quantile_crossing_rate,
    wmape,
)
from optidemand.forecasting.baselines import (
    BASELINE_REGISTRY,
    cold_start_dept_prior,
    predict_baseline,
)


def test_wrmsse_exact_zero_and_coherence() -> None:
    meta = pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "TX_1", "TX_1"],
            "state_id": ["CA", "CA", "TX", "TX"],
            "cat_id": ["FOODS", "HOBBIES", "FOODS", "HOBBIES"],
            "dept_id": ["FOODS_1", "HOBBIES_1", "FOODS_1", "HOBBIES_1"],
            "item_id": ["I1", "I2", "I1", "I2"],
        }
    )
    rng = np.random.default_rng(123)
    hist = rng.integers(0, 6, size=(4, 60)).astype(np.float64)
    rev28 = np.array([100.0, 50.0, 80.0, 20.0], dtype=np.float64)
    y_true = rng.integers(0, 6, size=(4, 7)).astype(np.float64)

    ev = M5HierarchicalEvaluator(meta, hist, rev28)
    exact = ev.score(y_true, y_true)
    assert exact["wrmsse"] == 0.0
    assert exact["max_coherence_error"] == 0.0
    assert len(exact["levels"]) == 12

    # Constant +1 error across all series -> positive coherent WRMSSE
    plus1 = ev.score(y_true, y_true + 1.0)
    assert plus1["wrmsse"] > 0.0
    assert plus1["max_coherence_error"] < 1e-9


def test_zero_denominator_and_quantile_metrics() -> None:
    y0 = np.zeros(5)
    p = np.ones(5)
    assert wmape(y0, p) is None

    # Pinball loss at 0.5 equals 0.5 * MAE
    y = np.array([0.0, 2.0, 4.0])
    q50 = np.array([1.0, 2.0, 1.0])
    assert np.isclose(pinball_loss(y, q50, 0.5), 0.5 * np.mean(np.abs(y - q50)))

    # Crossing detection & monotonic non-negative repair
    q_raw = np.array([[-1.0, 2.0, 1.5, 4.0], [0.5, 1.0, 2.0, 3.0]])
    assert np.isclose(quantile_crossing_rate(q_raw), 0.5)
    q_fix = enforce_non_negative_monotonic_quantiles(q_raw)
    assert np.all(q_fix >= 0.0)
    assert quantile_crossing_rate(q_fix) == 0.0
    assert interval_coverage(np.array([1.0, 2.5]), q_fix[:, 0], q_fix[:, 3]) == 1.0
    assert interval_width(q_fix[:, 0], q_fix[:, 3]) > 0.0


@pytest.mark.parametrize("name", BASELINE_REGISTRY)
def test_all_baselines_finite_non_negative_and_causal(name: str) -> None:
    hist = np.array(
        [
            [0, 0, 1, 2, 0, 3, 1, 0, 2, 1, 4, 0, 2, 3] * 4,
            [0] * 56,  # never-sold series
        ],
        dtype=np.float32,
    )
    mask = np.ones_like(hist, dtype=bool)
    mask[0, :5] = False  # pre-launch days
    pred = predict_baseline(name, hist, mask, horizon=28)
    assert pred.shape == (2, 28)
    assert np.all(np.isfinite(pred))
    assert np.all(pred >= 0.0)
    assert np.all(pred[1] == 0.0)


def test_cold_start_dept_prior_uses_group_mean() -> None:
    hist = np.array([[10.0] * 28, [0.0] * 28, [2.0] * 28], dtype=np.float32)
    mask = np.array([[True] * 28, [False] * 28, [True] * 28], dtype=bool)
    groups = np.array([0, 0, 1], dtype=np.int32)
    prior = cold_start_dept_prior(hist, mask, groups, window=28, horizon=7)
    assert prior.shape == (3, 7)
    assert np.allclose(prior[1], 10.0)
    assert np.allclose(prior[2], 2.0)
