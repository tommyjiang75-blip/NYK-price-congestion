"""Check allocation decomposition and common-growth invariance."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_forecast_structure import composition_ratio, spatial_error_components


def test_common_volume_error_leaves_allocation_perfect() -> None:
    actual = np.array([[[10.0, 4.0], [0.0, 8.0]], [[6.0, 3.0], [2.0, 0.0]]])
    result = spatial_error_components(actual, actual * 2)
    assert result["volume_deviance_per_trip"] > 0
    assert abs(result["allocation_deviance_per_trip"]) < 1e-9
    assert result["conditional_od_wape_percent"] < 1e-8
    assert result["decomposition_absolute_error"] < 1e-8


def test_misallocated_positive_counts_cannot_be_fixed_by_volume_scaling() -> None:
    actual = np.array([[[8.0], [2.0]], [[4.0], [6.0]]])
    prediction = np.array([[[2.0], [8.0]], [[6.0], [4.0]]])
    result = spatial_error_components(actual, prediction)
    scaled = spatial_error_components(actual, prediction * 3)
    assert result["volume_deviance_per_trip"] == 0
    assert result["allocation_deviance_per_trip"] > 0
    np.testing.assert_allclose(
        result["allocation_deviance_per_trip"], scaled["allocation_deviance_per_trip"], atol=1e-12
    )
    assert result["conditional_od_wape_percent"] == pytest.approx(scaled["conditional_od_wape_percent"])


def test_zero_predictions_are_floored_consistently_in_deviance_identity() -> None:
    actual = np.array([[[5.0], [0.0]], [[0.0], [3.0]]])
    prediction = np.array([[[0.0], [3.0]], [[0.0], [0.0]]])
    result = spatial_error_components(actual, prediction)
    assert all(np.isfinite(value) for value in result.values())
    assert result["observed_trips_in_zero_prediction_cells_percent"] == 100
    assert result["decomposition_absolute_error"] < 1e-8


def test_relative_growth_ratio_removes_common_count_multipliers() -> None:
    ratio = composition_ratio(8, 10, 20, 20)
    assert ratio == pytest.approx(0.8)
    assert composition_ratio(8, 10 * 1.7, 20, 20 * 1.7) == pytest.approx(ratio)
    assert composition_ratio(8 * 3, 10, 20 * 3, 20) == pytest.approx(ratio)
    with pytest.raises(ValueError):
        composition_ratio(0, 10, 20, 20)
