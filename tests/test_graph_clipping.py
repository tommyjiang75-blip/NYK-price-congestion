"""Graph smoothing must preserve the raw sum; clipping accounts for its change."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rolling_tensor_backtest as rolling


def test_graph_total_invariance_and_clipping_with_disconnected_zone() -> None:
    # The third zone is isolated. Opposite trends in the first two series
    # create negative future cell predictions and test a nonzero clipping mass.
    dates = pd.date_range("2023-01-01", periods=120)
    rows = []
    for t, date in enumerate(dates):
        rows.extend([
            {"date": date, "pickup": 0, "dropoff": 1, "trips": 150 - t},
            {"date": date, "pickup": 1, "dropoff": 0, "trips": 20 + 2 * t},
        ])
    daily = pd.DataFrame(rows)
    window = rolling.BacktestWindow(
        target_label="synthetic", cutoff=dates[-1] + pd.Timedelta(days=1),
        training_start=dates[0], training_end_exclusive=dates[-1] + pd.Timedelta(days=1),
        target_start=dates[-1] + pd.Timedelta(days=100),
        target_end_exclusive=dates[-1] + pd.Timedelta(days=128),
    )
    raw_totals = []
    clipping_masses = []
    for alpha in (0.0, 0.1, 1.0):
        prediction, _, diagnostics = rolling.graph_calendar_ridge_baseline(
            daily, window, 3, spatial_alpha=alpha
        )
        assert diagnostics["raw_total_invariance_max_abs_error"] < 1e-7
        raw_totals.append(diagnostics["raw_prediction_total"])
        clipping_masses.append(diagnostics["clipping_added_trips"])
        np.testing.assert_allclose(
            prediction.sum(), raw_totals[-1] + clipping_masses[-1],
            rtol=1e-12, atol=1e-8,
        )
    np.testing.assert_allclose(raw_totals, raw_totals[0], rtol=1e-10, atol=1e-7)
    assert max(clipping_masses) > 0
