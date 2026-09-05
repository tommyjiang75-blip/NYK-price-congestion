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
import rolling_tensor_backtest as rolling  # noqa: E402
import summarize_tensor_evaluation as evaluation  # noqa: E402
import summarize_zone_resolution_robustness as zone_robustness  # noqa: E402
import fit_selected_policy_tensor as policy_fit  # noqa: E402
import analyze_policy_mechanisms as mechanisms  # noqa: E402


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


def test_rolling_window_matches_policy_forecast_geometry() -> None:
    window = rolling.make_backtest_window("2025-02", train_days=35)
    assert window.training_start == pd.Timestamp("2024-12-01")
    assert window.training_end_exclusive == pd.Timestamp("2025-01-05")
    assert window.target_start == pd.Timestamp("2025-02-01")
    assert window.target_end_exclusive == pd.Timestamp("2025-03-01")


def test_graph_penalty_matches_edgewise_smoothness() -> None:
    adjacency = np.array([[0.0, 0.5], [0.5, 0.0]])
    graph = rolling.Graph(adjacency=adjacency, degree=adjacency.sum(axis=1))
    factor = np.array([[1.0, 2.0], [4.0, 6.0]])
    expected = 0.5 * 0.5 * np.sum((factor[0] - factor[1]) ** 2) * 2
    assert np.isclose(rolling.graph_penalty(factor, graph), expected)


def test_weekday_factor_forecast_preserves_matching_weekday_profile() -> None:
    training_dates = pd.date_range("2024-01-01", periods=28, freq="D")
    factors = np.column_stack(
        [training_dates.dayofweek.to_numpy() + 1.0, np.ones(len(training_dates))]
    )
    fit = rolling.CPFit(
        pickup_factor=np.ones((2, 2)),
        dropoff_factor=np.ones((2, 2)),
        time_factor=factors,
        initial_loss=1.0,
        final_loss=0.5,
        iterations=1,
        runtime_seconds=0.0,
        graph_edges=0,
    )
    target_dates = pd.date_range("2024-03-01", periods=7, freq="D")
    forecast = rolling.forecast_daily_factors(fit, training_dates, target_dates)
    np.testing.assert_allclose(forecast[:, 0], target_dates.dayofweek.to_numpy() + 1.0)


def test_graph_cp_smoke_is_nonnegative_and_reduces_objective() -> None:
    dates = pd.date_range("2024-01-01", periods=14, freq="D")
    pickup, dropoff, day, values = [], [], [], []
    for k in range(len(dates)):
        for i in range(2):
            for j in range(2):
                pickup.append(i)
                dropoff.append(j)
                day.append(k)
                values.append(float((i + 1) * (j + 1) * (1 + k % 7)))
    tensor = rolling.SparseDailyTensor(
        pickup=np.asarray(pickup),
        dropoff=np.asarray(dropoff),
        day=np.asarray(day),
        values=np.asarray(values),
        dates=dates,
        n_zones=2,
        value_scale=1.0,
    )
    config = rolling.ModelConfig(
        rank=2,
        spatial_alpha=0.01,
        temporal_alpha=0.01,
        train_days=14,
        seed=7,
        iterations=30,
        recency_half_life_days=0.0,
    )
    fit = rolling.fit_graph_cp(tensor, config)
    assert np.isfinite(fit.final_loss)
    assert fit.final_loss < fit.initial_loss
    prediction = rolling.predict_cp(fit, tensor, dates[:7], 0.0)
    assert np.isfinite(prediction).all()
    assert (prediction >= 0).all()


def test_forecast_metrics_keep_spatial_and_total_errors_distinct() -> None:
    actual = np.zeros((2, 2, 2), dtype=np.float64)
    actual[0, 0] = [10.0, 20.0]
    predicted = np.zeros_like(actual)
    predicted[1, 1] = [10.0, 20.0]
    metrics = rolling.forecast_metrics(actual, predicted)
    assert np.isclose(metrics["total_percent_error"], 0.0)
    assert np.isclose(metrics["daily_wape"], 0.0)
    assert np.isclose(metrics["origin_wape"], 2.0)
    assert np.isclose(metrics["destination_wape"], 2.0)
    assert np.isclose(metrics["od_wape"], 2.0)


def test_exact_sign_flip_test_enumerates_small_sample_null() -> None:
    p_value = evaluation.exact_sign_flip_pvalue(np.array([-1.0, -1.0, -1.0]))
    assert np.isclose(p_value, 0.25)


def test_empirical_actual_interval_inverts_signed_forecast_errors() -> None:
    lower, upper = policy_fit.empirical_actual_interval(
        100.0, np.array([-10.0, 10.0])
    )
    assert lower < 100.0 < upper
    assert np.isclose(lower, 100.0 / 1.095)
    assert np.isclose(upper, 100.0 / 0.905)


def test_policy_mechanism_flow_labels_separate_endpoint_exposure() -> None:
    pickup_inside = np.array([True, True, False, False])
    dropoff_inside = np.array([True, False, True, False])
    labels = mechanisms.flow_labels(pickup_inside, dropoff_inside)
    assert labels.tolist() == [
        "inside_to_inside",
        "cross_boundary",
        "cross_boundary",
        "outside_to_outside",
    ]


def test_policy_mechanism_rank_summary_includes_policy_origin() -> None:
    summary = mechanisms.rank_summary(
        "diagnostic", policy_value=-2.0, historical=pd.Series([-1.0, 0.0, 1.0])
    )
    assert summary["policy_rank_ascending"] == 1
    assert summary["origins_including_policy"] == 4
    assert summary["historical_origins"] == 3


def test_calendar_ridge_baseline_uses_only_training_dates() -> None:
    dates = pd.date_range("2023-01-01", periods=120, freq="D")
    daily = pd.DataFrame(
        {
            "date": dates,
            "pickup": np.zeros(len(dates), dtype=int),
            "dropoff": np.ones(len(dates), dtype=int),
            "trips": 100 + 10 * dates.dayofweek.to_numpy(),
        }
    )
    window = rolling.BacktestWindow(
        target_label="synthetic",
        cutoff=pd.Timestamp("2023-03-02"),
        training_start=pd.Timestamp("2023-01-01"),
        training_end_exclusive=pd.Timestamp("2023-03-02"),
        target_start=pd.Timestamp("2023-03-10"),
        target_end_exclusive=pd.Timestamp("2023-03-17"),
    )
    prediction, target_dates = rolling.calendar_ridge_baseline(
        daily, window, n_zones=2, ridge=1.0
    )
    assert prediction.shape == (2, 2, 7)
    assert len(target_dates) == 7
    assert np.isfinite(prediction).all()
    assert (prediction >= 0).all()


def test_daily_total_calibration_preserves_cp_spatial_shares() -> None:
    spatial = np.array(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[2.0, 1.0], [4.0, 3.0]],
        ]
    )
    calendar = np.ones_like(spatial)
    calendar[:, :, 0] *= 25.0
    calendar[:, :, 1] *= 50.0
    calibrated = rolling.calibrate_daily_totals(spatial, calendar)
    np.testing.assert_allclose(
        calibrated.sum(axis=(0, 1)), calendar.sum(axis=(0, 1))
    )
    np.testing.assert_allclose(
        calibrated[:, :, 0] / calibrated[:, :, 0].sum(),
        spatial[:, :, 0] / spatial[:, :, 0].sum(),
    )


def test_sparse_daily_share_tensor_normalizes_each_training_day() -> None:
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
            "pickup": [0, 1, 0],
            "dropoff": [1, 0, 1],
            "trips": [30, 70, 50],
        }
    )
    window = rolling.BacktestWindow(
        target_label="synthetic",
        cutoff=pd.Timestamp("2024-01-03"),
        training_start=pd.Timestamp("2024-01-01"),
        training_end_exclusive=pd.Timestamp("2024-01-03"),
        target_start=pd.Timestamp("2024-02-01"),
        target_end_exclusive=pd.Timestamp("2024-02-02"),
    )
    tensor = rolling.sparse_training_tensor(
        daily, window, n_zones=2, normalize_daily_shares=True
    )
    recovered = tensor.values * tensor.value_scale
    np.testing.assert_allclose(
        np.bincount(tensor.day, weights=recovered, minlength=2), np.ones(2)
    )


def test_zero_graph_penalty_matches_independent_calendar_ridge() -> None:
    dates = pd.date_range("2023-01-01", periods=90, freq="D")
    rows = []
    for date in dates:
        for pickup in range(2):
            for dropoff in range(2):
                rows.append(
                    {
                        "date": date,
                        "pickup": pickup,
                        "dropoff": dropoff,
                        "trips": 20 + 3 * date.dayofweek + pickup + dropoff,
                    }
                )
    daily = pd.DataFrame(rows)
    window = rolling.BacktestWindow(
        target_label="synthetic",
        cutoff=pd.Timestamp("2023-03-02"),
        training_start=pd.Timestamp("2023-01-01"),
        training_end_exclusive=pd.Timestamp("2023-03-02"),
        target_start=pd.Timestamp("2023-03-10"),
        target_end_exclusive=pd.Timestamp("2023-03-17"),
    )
    independent, _ = rolling.calendar_ridge_baseline(daily, window, 2, ridge=1.0)
    graph_model, _, diagnostics = rolling.graph_calendar_ridge_baseline(
        daily, window, 2, spatial_alpha=0.0, ridge=1.0
    )
    np.testing.assert_allclose(graph_model, independent, rtol=1e-9, atol=1e-8)
    assert diagnostics["strictly_convex_from_ridge"]


def test_convex_forecast_ensemble_is_nonnegative_and_respects_endpoints() -> None:
    first = np.array([[[2.0, 4.0]]])
    second = np.array([[[6.0, 8.0]]])
    np.testing.assert_allclose(
        rolling.convex_forecast_ensemble(first, second, 0.25),
        np.array([[[5.0, 7.0]]]),
    )
    np.testing.assert_allclose(
        rolling.convex_forecast_ensemble(first, second, 1.0), first
    )
    assert (rolling.convex_forecast_ensemble(first, second, 0.5) >= 0).all()


def test_seasonal_yoy_is_weekday_aligned_and_ignores_post_cutoff_outcomes() -> None:
    dates = pd.date_range("2021-01-01", "2023-03-15", freq="D")
    daily = pd.DataFrame(
        {
            "date": dates,
            "pickup": np.zeros(len(dates), dtype=int),
            "dropoff": np.zeros(len(dates), dtype=int),
            "trips": 100 + dates.dayofweek.to_numpy(),
        }
    )
    window = rolling.make_backtest_window("2023-02", train_days=365)
    prediction, target_dates = rolling.seasonal_yoy_baseline(daily, window, 1)
    changed = daily.copy()
    changed.loc[changed["date"].ge(window.cutoff), "trips"] = 1_000_000
    changed_prediction, _ = rolling.seasonal_yoy_baseline(changed, window, 1)
    np.testing.assert_allclose(prediction, changed_prediction)
    lagged_dates = target_dates - pd.Timedelta(days=364)
    np.testing.assert_array_equal(target_dates.dayofweek, lagged_dates.dayofweek)


def test_convex_ensemble_obeys_wape_and_poisson_deviance_bounds() -> None:
    actual = np.array(
        [
            [[2.0, 5.0], [8.0, 3.0]],
            [[1.0, 4.0], [7.0, 9.0]],
        ]
    )
    first = np.array(
        [
            [[1.0, 7.0], [6.0, 2.0]],
            [[2.0, 3.0], [8.0, 6.0]],
        ]
    )
    second = np.array(
        [
            [[3.0, 4.0], [9.0, 4.0]],
            [[0.5, 6.0], [5.0, 11.0]],
        ]
    )
    weight = 0.3
    ensemble = rolling.convex_forecast_ensemble(first, second, weight)
    first_metrics = rolling.forecast_metrics(actual, first)
    second_metrics = rolling.forecast_metrics(actual, second)
    ensemble_metrics = rolling.forecast_metrics(actual, ensemble)
    for metric in (
        "daily_wape",
        "origin_wape",
        "destination_wape",
        "od_wape",
        "poisson_deviance_per_trip",
    ):
        bound = weight * first_metrics[metric] + (1.0 - weight) * second_metrics[metric]
        assert ensemble_metrics[metric] <= bound + 1e-12


def test_resolution_paired_statistics_are_exact_and_reproducible() -> None:
    differences = np.ones(3)
    assert zone_robustness.exact_sign_flip_pvalue(differences) == 0.25
    first = zone_robustness.bootstrap_mean_interval(differences, seed=7, draws=100)
    second = zone_robustness.bootstrap_mean_interval(differences, seed=7, draws=100)
    assert first == (1.0, 1.0)
    assert first == second
