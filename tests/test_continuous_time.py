from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import nyc_congestion_pricing_continuous_time_tensor_completion as model  # noqa: E402
import seasonal_placebo_counterfactual as seasonal  # noqa: E402
import download_tlc_data as downloader  # noqa: E402


def test_policy_cutoff_excludes_post_policy_january() -> None:
    assert model.POLICY_START_INDEX == 840
    assert model.TRAINING_TIME[0] == 0
    assert model.TRAINING_TIME[-1] == 839
    assert model.FORECAST_TIME[0] == 840
    assert model.FEBRUARY_TIME[0] == 1488
    assert np.intersect1d(model.TRAINING_TIME, model.FORECAST_TIME).size == 0


def test_subset_sparse_time_removes_post_cutoff_entries() -> None:
    sparse = model.SparseTensor(
        pickup=np.array([0, 0, 1]),
        dropoff=np.array([1, 1, 0]),
        time_index=np.array([839, 840, 1488]),
        values=np.array([2, 3, 4], dtype=np.float32),
        raw_rows=9,
        valid_rows=9,
        dropped_rows=0,
    )
    selected = model.subset_sparse_time(sparse, model.TRAINING_TIME)
    assert selected.time_index.tolist() == [839]
    assert selected.values.tolist() == [2.0]


def test_temporal_forecast_preserves_training_and_is_nonnegative() -> None:
    rng = np.random.default_rng(7)
    factors = rng.random((model.N_TIME, 2)) + 0.1
    before = factors[: model.POLICY_START_INDEX].copy()
    forecast = model.forecast_temporal_factor(
        factors,
        lag_order=3,
        differencing_lag=24,
        fit_end=model.POLICY_START_INDEX,
        forecast_end=model.N_TIME,
        ridge=1.0,
    )
    np.testing.assert_allclose(forecast[: model.POLICY_START_INDEX], before)
    assert np.isfinite(forecast).all()
    assert (forecast[model.FORECAST_TIME] > 0).all()


def test_hour_of_week_forecast_is_bounded_and_uses_matching_cells() -> None:
    timestamps = pd.date_range(model.TENSOR_START, periods=model.N_TIME, freq="h")
    codes = timestamps.dayofweek.to_numpy() * 24 + timestamps.hour.to_numpy()
    factors = np.ones((model.N_TIME, 1), dtype=np.float64)
    factors[: model.POLICY_START_INDEX, 0] = codes[: model.POLICY_START_INDEX] + 1
    result = model.forecast_hour_of_week_factor(
        factors, model.POLICY_START_INDEX, model.N_TIME
    )
    np.testing.assert_allclose(
        result[model.FORECAST_TIME, 0], codes[model.FORECAST_TIME] + 1
    )
    assert result[model.FORECAST_TIME].max() <= 168


def test_seasonal_ratio_prediction_uses_only_prior_information() -> None:
    monthly = []
    for month, trips in {
        "2023-01": 100,
        "2023-02": 200,
        "2024-01": 110,
        "2024-02": 250,
    }.items():
        row = {"month": month, "valid_trips": trips}
        for block in seasonal.BLOCK_LABELS:
            row[f"block_{block}_trips"] = trips / 4
        monthly.append(row)
    result = seasonal.seasonal_ratio_prediction(
        pd.DataFrame(monthly), "2024-02", "2024-01"
    )
    assert np.isclose(result["calibration_ratio"], 1.1)
    assert np.isclose(result["predicted_trips"], 220.0)
    assert result["actual_trips"] == 250.0


def test_inclusive_month_range_crosses_year_boundary() -> None:
    assert downloader.inclusive_month_range("2023-11", "2024-02") == [
        "2023-11",
        "2023-12",
        "2024-01",
        "2024-02",
    ]
