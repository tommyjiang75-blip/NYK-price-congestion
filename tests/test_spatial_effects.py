"""Checks for spatial count validation and effect aggregation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_spatial_effects import HISTORY, POLICY, TARGETS, od_counts, rolling_calibration, summarize_counts


def monthly_frame():
    return pd.DataFrame([
        {"model": "test", "radius_m": 800, "resolution": "test", "unit": "one",
         "target_month": target, "actual": 100., "predicted": 90.}
        for target in TARGETS
    ])


def test_policy_outcomes_do_not_enter_historical_validation():
    frame = monthly_frame()
    first = summarize_counts(frame).iloc[0]
    frame.loc[frame.target_month.eq(POLICY), "actual"] = 10000.
    second = summarize_counts(frame).iloc[0]
    for key in first.index[first.index.str.startswith("historical_")]:
        assert first[key] == second[key]
    assert second.policy_effect_trips == 9910
    assert first.historical_targets == len(HISTORY)
    assert first.historical_monthly_count_wape_percent == 10
    assert first.historical_signed_gap_percent == 10


def test_effect_sign_and_observed_denominator():
    frame = monthly_frame()
    frame.loc[frame.target_month.eq(POLICY), ["actual", "predicted"]] = [80, 100]
    result = summarize_counts(frame).iloc[0]
    assert result.policy_effect_trips == -20
    assert result.policy_effect_percent_observed == -25


def test_incomplete_duplicate_and_negative_counts_rejected():
    frame = monthly_frame()
    with pytest.raises(ValueError):
        summarize_counts(frame.iloc[:-1])
    with pytest.raises(ValueError):
        summarize_counts(pd.concat([frame, frame.iloc[:1]]))
    frame.loc[0, "predicted"] = -1
    with pytest.raises(ValueError):
        summarize_counts(frame)


def test_zero_volume_retains_count_effect_without_percentage():
    frame = monthly_frame()
    frame.actual = 0.
    result = summarize_counts(frame).iloc[0]
    assert result.policy_effect_trips == -90
    assert np.isnan(result.policy_effect_percent_observed)
    assert np.isnan(result.historical_monthly_count_wape_percent)


def test_od_margins_conserve_counts_and_effects():
    frame = pd.DataFrame([
        {"target_month": POLICY, "origin_group": i, "destination_group": j,
         "actual": i * j, "predicted": i + j}
        for i in range(1, 21) for j in range(1, 21)
    ])
    counts = od_counts(frame)
    city = counts[counts.resolution.eq("citywide")][["actual", "predicted"]].iloc[0]
    for resolution in ("origin", "destination", "od"):
        np.testing.assert_allclose(
            counts[counts.resolution.eq(resolution)][["actual", "predicted"]].sum(), city)
    with pytest.raises(ValueError):
        od_counts(frame.iloc[:-1])


def test_rolling_calibration_respects_information_gap():
    frames = []
    for name in ("higher_to_higher", "higher_to_lower", "lower_to_higher",
                 "lower_to_lower", "airport_or_other_endpoint"):
        part = monthly_frame()
        part["resolution"] = "coverage_class"
        part["unit"] = name
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True)
    detail, summary = rolling_calibration(frame)
    assert set(detail.target_month) == {f"2024-{m:02}" for m in range(8, 13)} | {POLICY}
    assert summary.validation_targets.eq(5).all()
    assert summary.calibrated_monthly_count_wape_percent.abs().max() < 1e-10
    august = detail[detail.target_month.eq("2024-08")]
    assert august.calibration_months.eq(5).all()
    assert august.last_calibration_end_exclusive.eq("2024-06-29").all()
    assert detail[detail.target_month.eq(POLICY)].calibration_months.eq(11).all()
    assert (pd.to_datetime(detail.last_calibration_end_exclusive)
            <= pd.to_datetime(detail.cutoff)).all()
    # July's target ends after August's cutoff and must not affect its scale.
    frame.loc[frame.target_month.eq("2024-07"), "actual"] = 100000
    changed, _ = rolling_calibration(frame)
    np.testing.assert_allclose(
        august.calibrated_predicted,
        changed[changed.target_month.eq("2024-08")].calibrated_predicted,
    )
    # Policy outcomes must not affect any calibrated counterfactual.
    frame.loc[frame.target_month.eq(POLICY), "actual"] = 200000
    changed_policy, _ = rolling_calibration(frame)
    np.testing.assert_allclose(changed.calibrated_predicted, changed_policy.calibrated_predicted)
