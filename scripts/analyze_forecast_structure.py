#!/usr/bin/env python3
"""Separate forecast volume, spatial allocation, and trip-composition errors.

All specifications and ensemble weights are fixed. The no-graph ensemble is
a post-benchmark diagnostic, not a newly selected forecasting model. Conditional
OD error uses observed daily totals for evaluation and is not a feasible forecast.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import rolling_tensor_backtest as rolling


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/audited_forecast_structure"
TARGETS = rolling.inclusive_months("2024-02", "2024-12") + ["2025-02"]


def spatial_error_components(actual: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """Use the existing deviance floor and an exact Poisson decomposition."""
    if actual.shape != prediction.shape or actual.ndim != 3:
        raise ValueError("expected matching origin-by-destination-by-day arrays")
    if not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise ValueError("inputs must be finite")
    if np.any(actual < 0) or np.any(prediction < 0):
        raise ValueError("inputs must be nonnegative")
    mu = np.maximum(prediction, 1e-10)
    observed_daily = actual.sum(axis=(0, 1))
    predicted_daily = mu.sum(axis=(0, 1))
    if np.any(observed_daily <= 0):
        raise ValueError("each observed day must have positive total")
    observed_share = actual / observed_daily[None, None, :]
    predicted_share = mu / predicted_daily[None, None, :]
    positive = actual > 0
    allocation_terms = np.zeros_like(mu)
    allocation_terms[positive] = actual[positive] * np.log(
        observed_share[positive] / predicted_share[positive]
    )
    allocation_deviance = 2 * allocation_terms.sum()
    volume_deviance = rolling.poisson_deviance(observed_daily, predicted_daily)
    total_deviance = rolling.poisson_deviance(actual, prediction)
    np.testing.assert_allclose(
        total_deviance, volume_deviance + allocation_deviance, rtol=1e-10, atol=1e-6
    )
    matched_total = predicted_share * observed_daily[None, None, :]
    total = actual.sum()
    return {
        "volume_deviance_per_trip": float(volume_deviance / total),
        "allocation_deviance_per_trip": float(allocation_deviance / total),
        "total_deviance_per_trip": float(total_deviance / total),
        "conditional_od_wape_percent": float(100 * np.abs(actual - matched_total).sum() / total),
        "observed_trips_in_zero_prediction_cells_percent": float(
            100 * actual[prediction <= 1e-10].sum() / total
        ),
        "decomposition_absolute_error": float(abs(total_deviance - volume_deviance - allocation_deviance)),
    }


def composition_ratio(observed_a: float, predicted_a: float, observed_b: float, predicted_b: float) -> float:
    """Relative growth for two groups, invariant to a common count multiplier."""
    values = np.array([observed_a, predicted_a, observed_b, predicted_b])
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("composition ratios require positive finite counts")
    return float((observed_a / predicted_a) / (observed_b / predicted_b))


def main() -> None:
    daily = pd.read_parquet(ROOT / "data/processed/daily_od_20zone_2021_2025.parquet")
    daily["date"] = pd.to_datetime(daily["date"])
    archived = pd.concat([
        pd.read_csv(ROOT / "outputs/audited_rolling_evaluation_20zone/fold_results.csv"),
        pd.read_csv(ROOT / "outputs/audited_graph_calendar_evaluation_20zone/fold_results.csv"),
        pd.read_csv(ROOT / "outputs/audited_seasonal_graph_evaluation_20zone/fold_results.csv"),
        pd.read_csv(ROOT / "outputs/audited_selected_policy_tensor/policy_counterfactual_comparison.csv").assign(target_month="2025-02"),
    ], ignore_index=True).drop_duplicates(["target_month", "model_spec"])
    rows = []
    for target in TARGETS:
        window = rolling.make_backtest_window(target, 365)
        actual, _ = rolling.dense_actual(daily, window.target_start, window.target_end_exclusive, 20)
        seasonal, _ = rolling.seasonal_yoy_baseline(daily, window, 20)
        graph = {
            alpha: rolling.graph_calendar_ridge_baseline(daily, window, 20, alpha)[0]
            for alpha in (0.0, 0.1, 1.0)
        }
        weekday, _ = rolling.weekday_mean_baseline(daily, window, 20)
        specs = {
            "seasonal_yoy_w365": seasonal,
            "weekday_mean_w365": weekday,
            "graph_calendar_s0_w365": graph[0.0],
            "graph_calendar_s0.1_w365": graph[0.1],
            "graph_calendar_s1_w365": graph[1.0],
            "seasonal_graph_s1_q0.1_w365": rolling.convex_forecast_ensemble(seasonal, graph[1.0], 0.1),
            "seasonal_graph_s0.1_q0.3_w365": rolling.convex_forecast_ensemble(seasonal, graph[0.1], 0.3),
            "diagnostic_seasonal_calendar_q0.3": rolling.convex_forecast_ensemble(seasonal, graph[0.0], 0.3),
        }
        for spec, prediction in specs.items():
            metrics = rolling.forecast_metrics(actual, prediction)
            frozen = archived[archived["target_month"].eq(target) & archived["model_spec"].eq(spec)]
            if len(frozen):
                for metric in ("predicted_total", "daily_wape", "od_wape", "poisson_deviance_per_trip"):
                    np.testing.assert_allclose(metrics[metric], frozen[metric].item(), rtol=1e-9, atol=1e-6)
            rows.append({
                "target_month": target, "model_spec": spec,
                "cutoff": str(window.cutoff.date()),
                "uses_target_outcomes_for_training": False,
                "uses_observed_daily_totals_for_conditional_metric": True,
                "post_benchmark_diagnostic_control": spec.startswith("diagnostic_"),
                **metrics, **spatial_error_components(actual, prediction),
            })
    frame = pd.DataFrame(rows)
    measures = ["daily_wape", "od_wape", "conditional_od_wape_percent", "volume_deviance_per_trip",
                "allocation_deviance_per_trip", "total_deviance_per_trip", "observed_trips_in_zero_prediction_cells_percent"]
    summary = frame[frame["target_month"].ne("2025-02")].groupby("model_spec")[measures].mean().reset_index()

    distance = pd.read_csv(ROOT / "outputs/audited_policy_mechanisms/distance_placebo_results.csv")
    flow = pd.read_csv(ROOT / "outputs/audited_policy_mechanisms/crz_flow_placebo_results.csv")
    contrasts = []
    for target in TARGETS:
        d = distance[distance["target_month"].eq(target) & distance["flow_class"].eq("all")].set_index("distance_group")
        f = flow[flow["target_month"].eq(target)].set_index("flow_class")
        for label, selected, a, b in (
            ("short_relative_to_long", d, "0_to_1_mile", "over_1_mile"),
            ("crz_endpoint_relative_to_outside", f, "endpoint_touches_crz", "outside_to_outside"),
        ):
            contrasts.append({
                "target_month": target, "contrast": label,
                "relative_growth_ratio": composition_ratio(selected.loc[a, "actual"], selected.loc[a, "predicted"], selected.loc[b, "actual"], selected.loc[b, "predicted"]),
                "observed_group_a_share_percent": float(100 * selected.loc[a, "actual"] / selected.loc[[a, b], "actual"].sum()),
                "predicted_group_a_share_percent": float(100 * selected.loc[a, "predicted"] / selected.loc[[a, b], "predicted"].sum()),
            })
    composition = pd.DataFrame(contrasts)
    composition_summary = []
    for name, group in composition.groupby("contrast"):
        policy = group[group["target_month"].eq("2025-02")].iloc[0]
        history = group[group["target_month"].ne("2025-02")]["relative_growth_ratio"]
        composition_summary.append({
            "contrast": name, "policy_ratio": policy["relative_growth_ratio"],
            "historical_min": history.min(), "historical_max": history.max(),
            "policy_rank_ascending": 1 + int((history < policy["relative_growth_ratio"]).sum()),
            "historical_months": len(history),
            "policy_observed_share_percent": policy["observed_group_a_share_percent"],
            "policy_predicted_share_percent": policy["predicted_group_a_share_percent"],
        })
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT / "fold_error_components.csv", index=False)
    summary.to_csv(OUTPUT / "historical_error_components.csv", index=False)
    composition.to_csv(OUTPUT / "composition_ratios.csv", index=False)
    pd.DataFrame(composition_summary).to_csv(OUTPUT / "composition_summary.csv", index=False)
    (OUTPUT / "run_audit.json").write_text(json.dumps({
        "diagnostic_only": True, "hyperparameters_retuned": False,
        "targets": TARGETS, "forecast_evaluations": len(frame),
        "conditional_metric_is_not_an_ex_ante_forecast": True,
        "non_graph_ensemble_is_post_benchmark_control": True,
        "all_available_archived_metrics_match": True,
        "poisson_prediction_floor": 1e-10,
        "max_decomposition_error": frame["decomposition_absolute_error"].max(),
        "composition_ratio_invariant_to_common_monthly_count_multiplier": True,
    }, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(pd.DataFrame(composition_summary).to_string(index=False))


if __name__ == "__main__":
    main()
