#!/usr/bin/env python3
"""Fit the frozen tensor model to the policy cutoff and forecast February 2025."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import rolling_tensor_backtest as rolling


REPO_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selected-specs",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_rolling_model_selection"
        / "selected_specs.csv",
    )
    parser.add_argument(
        "--evaluation-results",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_rolling_evaluation_20zone"
        / "fold_results.csv",
    )
    parser.add_argument(
        "--daily-cache",
        type=Path,
        default=REPO_DIR / "data" / "processed" / "daily_od_20zone_2022_2025.parquet",
    )
    parser.add_argument(
        "--share-evaluation-results",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_share_tensor_evaluation_20zone"
        / "fold_results.csv",
    )
    parser.add_argument(
        "--graph-selected-specs",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_graph_calendar_selection"
        / "selected_specs.csv",
    )
    parser.add_argument(
        "--graph-evaluation-results",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_graph_calendar_evaluation_20zone"
        / "fold_results.csv",
    )
    parser.add_argument(
        "--weather-graph-selected-specs",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_weather_graph_calendar_selection"
        / "selected_specs.csv",
    )
    parser.add_argument(
        "--weather-graph-evaluation-results",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_weather_graph_calendar_evaluation_20zone"
        / "fold_results.csv",
    )
    parser.add_argument(
        "--weather-csv",
        type=Path,
        default=REPO_DIR / "data" / "weather" / "central_park_ghcn_daily.csv",
    )
    parser.add_argument(
        "--seasonal-graph-selected-specs",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_seasonal_graph_selection"
        / "selected_specs.csv",
    )
    parser.add_argument(
        "--seasonal-graph-evaluation-results",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_seasonal_graph_evaluation_20zone"
        / "fold_results.csv",
    )
    parser.add_argument("--mapping", type=Path, default=rolling.DEFAULT_MAPPING)
    parser.add_argument("--spec-label", default="primary_tuning_winner")
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303, 404, 505])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_selected_policy_tensor",
    )
    return parser.parse_args()


def model_spec(row: pd.Series) -> str:
    return (
        f"cp_r{int(row['rank'])}_s{float(row['spatial_alpha']):g}"
        f"_t{float(row['temporal_alpha']):g}_w{int(row['train_days'])}"
    )


def factor_diagnostics(fit: rolling.CPFit, seed: int) -> dict:
    factors = {
        "pickup": fit.pickup_factor,
        "dropoff": fit.dropoff_factor,
        "time": fit.time_factor,
    }
    row = {"seed": seed, "rank": fit.pickup_factor.shape[1]}
    kruskal_sum = 0
    for name, factor in factors.items():
        singular = np.linalg.svd(factor, compute_uv=False)
        numerical_rank = int(np.linalg.matrix_rank(factor))
        row[f"{name}_numerical_rank"] = numerical_rank
        row[f"{name}_minimum_singular_value"] = float(singular[-1])
        row[f"{name}_condition_number"] = float(singular[0] / singular[-1])
        # Full column rank implies every column subset is independent, hence
        # the Kruskal rank equals the number of columns.
        kruskal_sum += numerical_rank if numerical_rank == factor.shape[1] else 0
    row["kruskal_rank_sum_if_full_column_rank"] = kruskal_sum
    row["kruskal_sufficient_condition"] = bool(
        kruskal_sum >= 2 * fit.pickup_factor.shape[1] + 2
    )
    return row


def empirical_actual_interval(
    prediction: float, signed_percent_errors: np.ndarray
) -> tuple[float, float]:
    lower_error, upper_error = np.quantile(signed_percent_errors, [0.025, 0.975])
    lower = prediction / (1.0 + upper_error / 100.0)
    upper = prediction / (1.0 + lower_error / 100.0)
    return float(min(lower, upper)), float(max(lower, upper))


def historical_errors(
    evaluation: pd.DataFrame, spec: str, family: str | None = None
) -> np.ndarray:
    selected = evaluation[evaluation["model_spec"].eq(spec)].copy()
    if family is not None:
        selected = selected[selected["model_family"].eq(family)]
    if selected.empty:
        raise ValueError(f"no historical evaluation rows for {spec}")
    return (
        selected.groupby("target_month")["total_percent_error"]
        .mean()
        .sort_index()
        .to_numpy(np.float64)
    )


def flow_class_table(
    observed: np.ndarray, predicted: np.ndarray, inside: np.ndarray
) -> pd.DataFrame:
    rows = []
    definitions = {
        "inside_to_inside": (inside, inside),
        "outside_to_inside": (~inside, inside),
        "inside_to_outside": (inside, ~inside),
        "outside_to_outside": (~inside, ~inside),
    }
    for label, (pickup, dropoff) in definitions.items():
        actual = float(observed[np.ix_(pickup, dropoff, np.ones(observed.shape[2], dtype=bool))].sum())
        counterfactual = float(
            predicted[np.ix_(pickup, dropoff, np.ones(predicted.shape[2], dtype=bool))].sum()
        )
        rows.append(
            {
                "flow_class": label,
                "observed": actual,
                "predicted_counterfactual": counterfactual,
                "observed_minus_predicted": actual - counterfactual,
                "gap_percent_of_observed": 100.0 * (actual - counterfactual) / actual,
            }
        )
    return pd.DataFrame(rows)


def plot_daily(
    dates: pd.DatetimeIndex,
    observed: np.ndarray,
    predicted: np.ndarray,
    output: Path,
    label: str = "Selected tensor",
) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(dates, observed.sum(axis=(0, 1)), label="Observed", linewidth=2)
    ax.plot(dates, predicted.sum(axis=(0, 1)), label=label, linewidth=2)
    ax.set_ylabel("Valid yellow-taxi trips per day")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output, dpi=240)
    plt.close(fig)


def plot_group_od(observed: np.ndarray, predicted: np.ndarray, names: list[str], output: Path) -> None:
    observed_total = observed.sum(axis=2)
    predicted_total = predicted.sum(axis=2)
    gap = np.divide(
        100.0 * (observed_total - predicted_total),
        observed_total,
        out=np.full_like(observed_total, np.nan),
        where=observed_total > 0,
    )
    bound = max(float(np.nanquantile(np.abs(gap), 0.95)), 1.0)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    image = ax.imshow(gap, cmap="RdBu_r", vmin=-bound, vmax=bound)
    labels = [name.replace("_", " ") for name in names]
    ax.set_xticks(range(20), labels, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(20), labels, fontsize=7)
    ax.axvline(3.5, color="black", linewidth=1.2)
    ax.axhline(3.5, color="black", linewidth=1.2)
    ax.set_xlabel("Drop-off group")
    ax.set_ylabel("Pickup group")
    ax.set_title("Selected-model February discrepancy (% of observed)")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    colorbar.set_label("Observed minus counterfactual (%)")
    fig.tight_layout()
    fig.savefig(output, dpi=240)
    plt.close(fig)


def plot_policy_intervals(comparison: pd.DataFrame, output: Path) -> None:
    labels = {
        "seasonal_yoy_w365": "Seasonal YoY",
        "seasonal_graph_s1_q0.1_w365": "Seasonal--graph daily",
        "seasonal_graph_s0.1_q0.3_w365": "Seasonal--graph balanced",
        "graph_calendar_s1_w365": "Graph calendar (strong)",
        "cp_r12_s0.1_t1_w365": "Graph CP",
    }
    selected = comparison[comparison["model_spec"].isin(labels)].copy()
    selected["label"] = selected["model_spec"].map(labels)
    selected["order"] = selected["model_spec"].map(
        {model: index for index, model in enumerate(labels)}
    )
    selected = selected.sort_values("order", ascending=False)
    y = np.arange(len(selected))
    point = selected["predicted_total"].to_numpy() / 1e6
    low = selected["empirical_actual_interval_low"].to_numpy() / 1e6
    high = selected["empirical_actual_interval_high"].to_numpy() / 1e6
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.errorbar(
        point,
        y,
        xerr=np.vstack([point - low, high - point]),
        fmt="o",
        color="#2563eb",
        ecolor="#2563eb",
        capsize=4,
        linewidth=2,
    )
    observed = float(selected["actual_total"].iloc[0]) / 1e6
    ax.axvline(observed, color="#dc2626", linestyle="--", linewidth=2, label="Observed")
    ax.set_yticks(y, selected["label"])
    ax.set_xlabel("February 2025 valid yellow-taxi trips (millions)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(output, dpi=240)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = pd.read_csv(args.selected_specs)
    selected = selected[selected["spec_label"].eq(args.spec_label)]
    if len(selected) != 1:
        raise ValueError(f"expected exactly one frozen spec labeled {args.spec_label}")
    spec = selected.iloc[0]
    daily = pd.read_parquet(args.daily_cache)
    daily["date"] = pd.to_datetime(daily["date"])
    window = rolling.make_backtest_window("2025-02", int(spec["train_days"]))
    tensor = rolling.sparse_training_tensor(daily, window, n_zones=20)
    observed, target_dates = rolling.dense_actual(
        daily, window.target_start, window.target_end_exclusive, n_zones=20
    )
    predictions = []
    seed_rows = []
    diagnostic_rows = []
    for seed in args.seeds:
        config = rolling.ModelConfig(
            rank=int(spec["rank"]),
            spatial_alpha=float(spec["spatial_alpha"]),
            temporal_alpha=float(spec["temporal_alpha"]),
            train_days=int(spec["train_days"]),
            seed=seed,
            iterations=int(spec["iterations"]),
            recency_half_life_days=float(spec["recency_half_life_days"]),
        )
        fit = rolling.fit_graph_cp(tensor, config)
        prediction = rolling.predict_cp(
            fit, tensor, target_dates, config.recency_half_life_days
        )
        predictions.append(prediction)
        row = {"seed": seed, "model_spec": model_spec(spec)}
        row.update(rolling.forecast_metrics(observed, prediction))
        row.update(
            {
                "initial_objective": fit.initial_loss,
                "final_objective": fit.final_loss,
                "runtime_seconds": fit.runtime_seconds,
            }
        )
        seed_rows.append(row)
        diagnostic_rows.append(factor_diagnostics(fit, seed))
        np.savez_compressed(
            output_dir / f"selected_factors_seed{seed}.npz",
            pickup_factor=fit.pickup_factor,
            dropoff_factor=fit.dropoff_factor,
            time_factor=fit.time_factor,
        )
    ensemble = np.mean(predictions, axis=0)
    np.savez_compressed(
        output_dir / "selected_policy_ensemble_prediction.npz",
        prediction=ensemble,
        target_dates=target_dates.to_numpy(),
        seeds=np.asarray(args.seeds),
    )
    pd.DataFrame(seed_rows).to_csv(output_dir / "policy_seed_results.csv", index=False)
    diagnostics = pd.DataFrame(diagnostic_rows)
    diagnostics.to_csv(output_dir / "factor_identifiability_diagnostics.csv", index=False)

    weekday_prediction, _ = rolling.weekday_mean_baseline(daily, window, 20)
    seasonal = rolling.seasonal_yoy_baseline(daily, window, 20)
    if seasonal is None:
        raise ValueError("seasonal baseline unavailable for February 2025")
    seasonal_prediction, _ = seasonal
    calibration_window = rolling.make_backtest_window("2025-02", 365)
    calendar_prediction, _ = rolling.calendar_ridge_baseline(
        daily, calibration_window, 20, ridge=1.0
    )
    hierarchical_prediction = rolling.calibrate_daily_totals(
        ensemble, calendar_prediction
    )
    share_tensor = rolling.sparse_training_tensor(
        daily, window, 20, normalize_daily_shares=True
    )
    share_predictions = []
    for seed in args.seeds:
        share_config = rolling.ModelConfig(
            rank=int(spec["rank"]),
            spatial_alpha=float(spec["spatial_alpha"]),
            temporal_alpha=float(spec["temporal_alpha"]),
            train_days=int(spec["train_days"]),
            seed=seed,
            iterations=int(spec["iterations"]),
            recency_half_life_days=float(spec["recency_half_life_days"]),
        )
        share_fit = rolling.fit_graph_cp(share_tensor, share_config)
        raw_share_prediction = rolling.predict_cp(
            share_fit,
            share_tensor,
            target_dates,
            share_config.recency_half_life_days,
        )
        share_predictions.append(
            rolling.calibrate_daily_totals(
                raw_share_prediction, calendar_prediction
            )
        )
    share_ensemble = np.mean(share_predictions, axis=0)
    graph_selected = pd.read_csv(args.graph_selected_specs)
    graph_predictions = {}
    for _, graph_spec in graph_selected.iterrows():
        graph_prediction, _, _ = rolling.graph_calendar_ridge_baseline(
            daily,
            calibration_window,
            20,
            spatial_alpha=float(graph_spec["spatial_alpha"]),
            ridge=1.0,
        )
        graph_predictions[str(graph_spec["model_spec"])] = graph_prediction
    seasonal_graph_selected = pd.read_csv(args.seasonal_graph_selected_specs)
    seasonal_graph_predictions = {}
    for _, ensemble_spec in seasonal_graph_selected.iterrows():
        alpha = float(ensemble_spec["spatial_alpha"])
        graph_name = f"graph_calendar_s{alpha:g}_w365"
        if graph_name not in graph_predictions:
            graph_prediction, _, _ = rolling.graph_calendar_ridge_baseline(
                daily,
                calibration_window,
                20,
                spatial_alpha=alpha,
                ridge=1.0,
            )
            graph_predictions[graph_name] = graph_prediction
        seasonal_graph_predictions[str(ensemble_spec["model_spec"])] = (
            rolling.convex_forecast_ensemble(
                seasonal_prediction,
                graph_predictions[graph_name],
                float(ensemble_spec["seasonal_weight"]),
            )
        )
    weather = pd.read_csv(args.weather_csv)
    weather_graph_selected = pd.read_csv(args.weather_graph_selected_specs)
    weather_graph_predictions = {}
    for _, graph_spec in weather_graph_selected.iterrows():
        graph_prediction, _, _ = rolling.graph_calendar_ridge_baseline(
            daily,
            calibration_window,
            20,
            spatial_alpha=float(graph_spec["spatial_alpha"]),
            ridge=1.0,
            weather=weather,
        )
        weather_graph_predictions[str(graph_spec["model_spec"])] = graph_prediction
    evaluation = pd.read_csv(args.evaluation_results)
    if args.share_evaluation_results.exists():
        evaluation = pd.concat(
            [evaluation, pd.read_csv(args.share_evaluation_results)], ignore_index=True
        )
    if args.graph_evaluation_results.exists():
        evaluation = pd.concat(
            [evaluation, pd.read_csv(args.graph_evaluation_results)], ignore_index=True
        )
    if args.weather_graph_evaluation_results.exists():
        evaluation = pd.concat(
            [evaluation, pd.read_csv(args.weather_graph_evaluation_results)],
            ignore_index=True,
        )
    if args.seasonal_graph_evaluation_results.exists():
        evaluation = pd.concat(
            [evaluation, pd.read_csv(args.seasonal_graph_evaluation_results)],
            ignore_index=True,
        )
    comparison_predictions = {
        model_spec(spec): ensemble,
        f"hiercal365_{model_spec(spec)}": hierarchical_prediction,
        f"sharecal365_{model_spec(spec)}": share_ensemble,
        f"weekday_mean_w{int(spec['train_days'])}": weekday_prediction,
        f"seasonal_yoy_w{int(spec['train_days'])}": seasonal_prediction,
        f"calendar_ridge_w{int(spec['train_days'])}": calendar_prediction,
        **graph_predictions,
        **weather_graph_predictions,
        **seasonal_graph_predictions,
    }
    comparison_rows = []
    for name, prediction in comparison_predictions.items():
        metrics = rolling.forecast_metrics(observed, prediction)
        errors = historical_errors(evaluation, name)
        lower, upper = empirical_actual_interval(metrics["predicted_total"], errors)
        comparison_rows.append(
            {
                "model_spec": name,
                **metrics,
                "historical_error_months": len(errors),
                "empirical_actual_interval_low": lower,
                "empirical_actual_interval_high": upper,
                "observed_inside_empirical_interval": bool(
                    lower <= metrics["actual_total"] <= upper
                ),
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(output_dir / "policy_counterfactual_comparison.csv", index=False)
    plot_policy_intervals(
        comparison, output_dir / "policy_forecasts_with_empirical_intervals.png"
    )

    mapping = pd.read_csv(args.mapping).sort_values("LocationID")
    group_meta = (
        mapping.sort_values("aggregated_group_id")
        .drop_duplicates("aggregated_group_id")
        .sort_values("aggregated_group_id")
    )
    inside = group_meta["is_inside_crz"].astype(bool).to_numpy()
    flow_tables = []
    spatial_predictions = [
        (model_spec(spec), ensemble),
        (f"hiercal365_{model_spec(spec)}", hierarchical_prediction),
        (f"sharecal365_{model_spec(spec)}", share_ensemble),
        *graph_predictions.items(),
        *weather_graph_predictions.items(),
        *seasonal_graph_predictions.items(),
    ]
    for name, prediction in spatial_predictions:
        table = flow_class_table(observed, prediction, inside)
        table.insert(0, "model_spec", name)
        flow_tables.append(table)
    pd.concat(flow_tables, ignore_index=True).to_csv(
        output_dir / "selected_crz_flow_gaps.csv", index=False
    )
    group_rows = []
    for name, prediction in spatial_predictions:
        for group in range(20):
            pickup_actual = float(observed[group].sum())
            pickup_predicted = float(prediction[group].sum())
            dropoff_actual = float(observed[:, group].sum())
            dropoff_predicted = float(prediction[:, group].sum())
            group_rows.append(
                {
                    "model_spec": name,
                    "aggregated_group_id": group + 1,
                    "aggregated_group_name": group_meta.iloc[group]["aggregated_group_name"],
                    "is_inside_crz": bool(inside[group]),
                    "pickup_observed": pickup_actual,
                    "pickup_predicted": pickup_predicted,
                    "pickup_gap_percent_of_observed": 100.0 * (pickup_actual - pickup_predicted) / pickup_actual,
                    "dropoff_observed": dropoff_actual,
                    "dropoff_predicted": dropoff_predicted,
                    "dropoff_gap_percent_of_observed": 100.0 * (dropoff_actual - dropoff_predicted) / dropoff_actual,
                }
            )
    pd.DataFrame(group_rows).to_csv(output_dir / "selected_group_gaps.csv", index=False)

    theory = {
        "nonnegative_factors_all_seeds": bool(
            all(
                np.all(prediction >= 0) and np.isfinite(prediction).all()
                for prediction in predictions
            )
        ),
        "kruskal_sufficient_condition_all_seeds": bool(
            diagnostics["kruskal_sufficient_condition"].all()
        ),
        "uniqueness_scope": "sufficient exact-CP factor condition up to permutation and scaling; not a causal-identification claim",
        "ensemble_total_standard_deviation": float(
            np.std([prediction.sum() for prediction in predictions], ddof=1)
        ),
        "ensemble_total_coefficient_of_variation": float(
            np.std([prediction.sum() for prediction in predictions], ddof=1)
            / np.mean([prediction.sum() for prediction in predictions])
        ),
        "share_cp_daily_mass_matches_calendar": bool(
            np.allclose(
                share_ensemble.sum(axis=(0, 1)),
                calendar_prediction.sum(axis=(0, 1)),
                rtol=1e-10,
                atol=1e-8,
            )
        ),
    }
    (output_dir / "model_property_audit.json").write_text(
        json.dumps(theory, indent=2) + "\n", encoding="utf-8"
    )
    plot_daily(
        target_dates,
        observed,
        ensemble,
        output_dir / "selected_daily_observed_vs_counterfactual.png",
    )
    plot_group_od(
        observed,
        ensemble,
        group_meta["aggregated_group_name"].tolist(),
        output_dir / "selected_group_od_gap_heatmap.png",
    )
    plot_group_od(
        observed,
        hierarchical_prediction,
        group_meta["aggregated_group_name"].tolist(),
        output_dir / "hierarchical_group_od_gap_heatmap.png",
    )
    plot_group_od(
        observed,
        share_ensemble,
        group_meta["aggregated_group_name"].tolist(),
        output_dir / "share_cp_group_od_gap_heatmap.png",
    )
    for graph_label in ("primary_daily_wape", "balanced_pareto"):
        graph_row = graph_selected[graph_selected["spec_label"].eq(graph_label)]
        if not graph_row.empty:
            graph_name = str(graph_row.iloc[0]["model_spec"])
            plot_group_od(
                observed,
                graph_predictions[graph_name],
                group_meta["aggregated_group_name"].tolist(),
                output_dir / f"{graph_label}_group_od_gap_heatmap.png",
            )
    for graph_label in ("primary_daily_wape", "balanced_pareto"):
        graph_row = weather_graph_selected[
            weather_graph_selected["spec_label"].eq(graph_label)
        ]
        if not graph_row.empty:
            graph_name = str(graph_row.iloc[0]["model_spec"])
            plot_group_od(
                observed,
                weather_graph_predictions[graph_name],
                group_meta["aggregated_group_name"].tolist(),
                output_dir / f"weather_{graph_label}_group_od_gap_heatmap.png",
            )
            if graph_label == "primary_daily_wape":
                plot_daily(
                    target_dates,
                    observed,
                    weather_graph_predictions[graph_name],
                    output_dir / "weather_graph_daily_observed_vs_counterfactual.png",
                    label="Weather-conditional graph calendar",
                )
    for ensemble_label in ("primary_tuning_winner", "balanced_multiscale"):
        ensemble_row = seasonal_graph_selected[
            seasonal_graph_selected["spec_label"].eq(ensemble_label)
        ]
        if not ensemble_row.empty:
            ensemble_name = str(ensemble_row.iloc[0]["model_spec"])
            plot_group_od(
                observed,
                seasonal_graph_predictions[ensemble_name],
                group_meta["aggregated_group_name"].tolist(),
                output_dir / f"seasonal_graph_{ensemble_label}_group_od_gap_heatmap.png",
            )
            plot_daily(
                target_dates,
                observed,
                seasonal_graph_predictions[ensemble_name],
                output_dir / f"seasonal_graph_{ensemble_label}_daily.png",
                label=f"Seasonal--graph {ensemble_label.replace('_', ' ')}",
            )
    print(comparison.to_string(index=False))
    print("\n", json.dumps(theory, indent=2))


if __name__ == "__main__":
    main()
