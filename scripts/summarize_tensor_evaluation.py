#!/usr/bin/env python3
"""Summarize frozen rolling evaluation into paper tables and figures."""

from __future__ import annotations

import argparse
import itertools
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


REPO_DIR = Path(__file__).resolve().parents[1]
METRICS = [
    "total_percent_error",
    "daily_wape",
    "origin_wape",
    "destination_wape",
    "od_wape",
    "poisson_deviance_per_trip",
    "runtime_seconds",
]
BASELINE_FAMILIES = {"weekday_mean", "seasonal_yoy", "calendar_ridge"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation-results",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_rolling_evaluation_20zone"
        / "fold_results.csv",
    )
    parser.add_argument(
        "--selected-specs",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_rolling_model_selection"
        / "selected_specs.csv",
    )
    parser.add_argument(
        "--additional-results",
        nargs="*",
        type=Path,
        default=[
            REPO_DIR
            / "outputs"
            / "audited_share_tensor_evaluation_20zone"
            / "fold_results.csv",
            REPO_DIR
            / "outputs"
            / "audited_graph_calendar_evaluation_20zone"
            / "fold_results.csv",
            REPO_DIR
            / "outputs"
            / "audited_weather_graph_calendar_evaluation_20zone"
            / "fold_results.csv",
            REPO_DIR
            / "outputs"
            / "audited_seasonal_graph_evaluation_20zone"
            / "fold_results.csv",
        ],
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
        "--weather-graph-selected-specs",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_weather_graph_calendar_selection"
        / "selected_specs.csv",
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
        "--tuning-summary",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_rolling_tuning_20zone_complete"
        / "configuration_summary.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_rolling_paper_results",
    )
    parser.add_argument("--expected-folds", type=int, default=11)
    parser.add_argument("--expected-seeds", type=int, default=5)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20250702)
    return parser.parse_args()


def spec_name(row: pd.Series) -> str:
    return (
        f"cp_r{int(row['rank'])}_s{float(row['spatial_alpha']):g}"
        f"_t{float(row['temporal_alpha']):g}_w{int(row['train_days'])}"
    )


def bootstrap_mean_interval(
    values: np.ndarray, repetitions: int, seed: int
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(repetitions, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def exact_sign_flip_pvalue(differences: np.ndarray) -> float:
    differences = np.asarray(differences, dtype=np.float64)
    observed = abs(float(differences.mean()))
    if len(differences) > 20:
        raise ValueError("exact sign-flip test is limited to 20 paired folds")
    null = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        null.append(abs(float(np.mean(differences * np.asarray(signs)))))
    null_array = np.asarray(null)
    return float(np.count_nonzero(null_array >= observed - 1e-15) / len(null_array))


def validate_evaluation(
    raw: pd.DataFrame,
    tensor_specs: list[str],
    expected_folds: int,
    expected_seeds: int,
) -> None:
    tensor = raw[raw["model_spec"].isin(tensor_specs)]
    counts = tensor.groupby("model_spec").agg(
        folds=("target_month", "nunique"), seeds=("seed", "nunique")
    )
    bad = counts[
        counts["folds"].ne(expected_folds) | counts["seeds"].ne(expected_seeds)
    ]
    if len(counts) != len(tensor_specs) or not bad.empty:
        raise ValueError(
            "evaluation is incomplete; expected every frozen tensor specification "
            f"to have {expected_folds} folds and {expected_seeds} seeds\n{counts}"
        )
    modeled = raw[
        raw["model_family"].isin(
            ["graph_cp", "hierarchical_graph_cp", "hierarchical_share_cp"]
        )
    ]
    all_counts = modeled.groupby("model_spec").agg(
        folds=("target_month", "nunique"), seeds=("seed", "nunique")
    )
    incomplete = all_counts[
        all_counts["folds"].ne(expected_folds)
        | all_counts["seeds"].ne(expected_seeds)
    ]
    if not incomplete.empty:
        raise ValueError(f"one or more tensor variants are incomplete\n{incomplete}")
    deterministic = raw[
        raw["model_family"].isin(
            [
                "graph_calendar_ridge",
                "weather_graph_calendar_ridge",
                "seasonal_graph_ensemble",
            ]
        )
    ]
    deterministic_counts = deterministic.groupby("model_spec").agg(
        folds=("target_month", "nunique")
    )
    bad_deterministic = deterministic_counts[
        deterministic_counts["folds"].ne(expected_folds)
    ]
    if not bad_deterministic.empty:
        raise ValueError(
            f"one or more deterministic graph models are incomplete\n{bad_deterministic}"
        )
    if raw["uses_target_outcomes_for_training"].astype(str).str.lower().eq("true").any():
        raise ValueError("evaluation contains a target-leakage flag")


def fold_level(raw: pd.DataFrame) -> pd.DataFrame:
    result = (
        raw.groupby(["model_spec", "model_family", "target_month"], as_index=False)[METRICS]
        .mean()
        .sort_values(["model_spec", "target_month"])
    )
    result["multiscale_mean_wape"] = result[
        ["daily_wape", "origin_wape", "destination_wape", "od_wape"]
    ].mean(axis=1)
    return result


def paper_summary(
    folds: pd.DataFrame,
    label_lookup: dict[str, str],
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for index, (model, group) in enumerate(folds.groupby("model_spec", sort=False)):
        daily_low, daily_high = bootstrap_mean_interval(
            group["daily_wape"].to_numpy(), repetitions, seed + index
        )
        absolute_total = np.abs(group["total_percent_error"].to_numpy())
        total_low, total_high = bootstrap_mean_interval(
            absolute_total, repetitions, seed + 10_000 + index
        )
        rows.append(
            {
                "model_spec": model,
                "paper_label": label_lookup.get(model, model),
                "folds": group["target_month"].nunique(),
                "mean_daily_wape_percent": 100.0 * group["daily_wape"].mean(),
                "daily_wape_ci95_low_percent": 100.0 * daily_low,
                "daily_wape_ci95_high_percent": 100.0 * daily_high,
                "mean_absolute_monthly_error_percent": absolute_total.mean(),
                "monthly_error_ci95_low_percent": total_low,
                "monthly_error_ci95_high_percent": total_high,
                "mean_signed_monthly_error_percent": group["total_percent_error"].mean(),
                "mean_origin_wape_percent": 100.0 * group["origin_wape"].mean(),
                "mean_destination_wape_percent": 100.0 * group["destination_wape"].mean(),
                "mean_od_wape_percent": 100.0 * group["od_wape"].mean(),
                "mean_multiscale_wape_percent": 100.0
                * group["multiscale_mean_wape"].mean(),
                "mean_poisson_deviance_per_trip": group["poisson_deviance_per_trip"].mean(),
                "mean_runtime_seconds": group["runtime_seconds"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["mean_daily_wape_percent", "mean_absolute_monthly_error_percent"]
    )


def paired_comparisons(
    folds: pd.DataFrame, primary: str, repetitions: int, seed: int
) -> pd.DataFrame:
    primary_frame = folds[folds["model_spec"].eq(primary)][
        ["target_month", "daily_wape"]
    ].rename(columns={"daily_wape": "primary_daily_wape"})
    rows = []
    for index, baseline in enumerate(
        folds.loc[
            folds["model_family"].isin(BASELINE_FAMILIES), "model_spec"
        ].unique()
    ):
        comparison = primary_frame.merge(
            folds[folds["model_spec"].eq(baseline)][["target_month", "daily_wape"]],
            on="target_month",
            how="inner",
        )
        difference = comparison["primary_daily_wape"] - comparison["daily_wape"]
        low, high = bootstrap_mean_interval(
            difference.to_numpy(), repetitions, seed + index
        )
        rows.append(
            {
                "primary_model": primary,
                "comparison_model": baseline,
                "paired_folds": len(comparison),
                "mean_daily_wape_difference_percentage_points": 100.0 * difference.mean(),
                "ci95_low_percentage_points": 100.0 * low,
                "ci95_high_percentage_points": 100.0 * high,
                "exact_sign_flip_p_two_sided": exact_sign_flip_pvalue(difference.to_numpy()),
                "primary_wins_folds": int((difference < 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def paired_graph_ablation(
    folds: pd.DataFrame,
    selected_specs: pd.DataFrame,
    variant: str,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    """Compare each selected graph penalty with alpha=0 on matched folds."""
    control_rows = selected_specs[selected_specs["spec_label"].eq("no_graph_ablation")]
    if len(control_rows) != 1:
        raise ValueError(f"expected one no-graph specification for {variant}")
    control = str(control_rows.iloc[0]["model_spec"])
    rows = []
    metrics = [
        ("daily_wape", 100.0, "percentage_points"),
        ("origin_wape", 100.0, "percentage_points"),
        ("destination_wape", 100.0, "percentage_points"),
        ("od_wape", 100.0, "percentage_points"),
        ("multiscale_mean_wape", 100.0, "percentage_points"),
        ("poisson_deviance_per_trip", 1.0, "deviance_per_trip"),
    ]
    treated_rows = selected_specs[
        selected_specs["spec_label"].isin(["primary_daily_wape", "balanced_pareto"])
    ]
    for model_index, (_, selected_row) in enumerate(treated_rows.iterrows()):
        treated = str(selected_row["model_spec"])
        for metric_index, (metric, scale, unit) in enumerate(metrics):
            pair = folds[folds["model_spec"].eq(treated)][
                ["target_month", metric]
            ].rename(columns={metric: "treated"})
            pair = pair.merge(
                folds[folds["model_spec"].eq(control)][["target_month", metric]].rename(
                    columns={metric: "control"}
                ),
                on="target_month",
                validate="one_to_one",
            )
            difference = pair["treated"] - pair["control"]
            low, high = bootstrap_mean_interval(
                difference.to_numpy(),
                repetitions,
                seed + 100 * model_index + metric_index,
            )
            rows.append(
                {
                    "variant": variant,
                    "treated_model": treated,
                    "control_model": control,
                    "metric": metric,
                    "paired_folds": len(pair),
                    "difference_unit": unit,
                    "mean_scaled_difference": scale * difference.mean(),
                    "ci95_low_scaled": scale * low,
                    "ci95_high_scaled": scale * high,
                    "exact_sign_flip_p_two_sided": exact_sign_flip_pvalue(
                        difference.to_numpy()
                    ),
                    "treated_wins_folds": int((difference < 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def paired_seasonal_graph_ablation(
    folds: pd.DataFrame,
    selected_specs: pd.DataFrame,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    """Test frozen ensembles against both components and audit the L1 bound."""
    seasonal_rows = selected_specs[
        selected_specs["spec_label"].eq("pure_seasonal_ablation")
    ]
    if len(seasonal_rows) != 1:
        raise ValueError("expected one pure-seasonal ensemble ablation")
    seasonal = str(seasonal_rows.iloc[0]["model_spec"])
    treated_rows = selected_specs[
        selected_specs["spec_label"].isin(
            ["primary_tuning_winner", "balanced_multiscale"]
        )
    ]
    rows = []
    metrics = [
        ("daily_wape", 100.0, "percentage_points"),
        ("origin_wape", 100.0, "percentage_points"),
        ("destination_wape", 100.0, "percentage_points"),
        ("od_wape", 100.0, "percentage_points"),
        ("multiscale_mean_wape", 100.0, "percentage_points"),
        ("poisson_deviance_per_trip", 1.0, "deviance_per_trip"),
    ]
    for model_index, (_, selected_row) in enumerate(treated_rows.iterrows()):
        treated = str(selected_row["model_spec"])
        alpha = float(selected_row["spatial_alpha"])
        seasonal_weight = float(selected_row["seasonal_weight"])
        graph_rows = selected_specs[
            selected_specs["seasonal_weight"].eq(0.0)
            & selected_specs["spatial_alpha"].eq(alpha)
        ]
        if len(graph_rows) != 1:
            raise ValueError(f"expected one graph-only control at alpha={alpha:g}")
        graph = str(graph_rows.iloc[0]["model_spec"])
        for metric_index, (metric, scale, unit) in enumerate(metrics):
            columns = ["target_month", metric]
            treated_frame = folds[folds["model_spec"].eq(treated)][columns].rename(
                columns={metric: "treated"}
            )
            seasonal_frame = folds[folds["model_spec"].eq(seasonal)][columns].rename(
                columns={metric: "seasonal"}
            )
            graph_frame = folds[folds["model_spec"].eq(graph)][columns].rename(
                columns={metric: "graph"}
            )
            joint = treated_frame.merge(
                seasonal_frame, on="target_month", validate="one_to_one"
            ).merge(graph_frame, on="target_month", validate="one_to_one")
            convex_bound = (
                seasonal_weight * joint["seasonal"]
                + (1.0 - seasonal_weight) * joint["graph"]
            )
            bound_ok = bool((joint["treated"] <= convex_bound + 1e-12).all())
            for control_name, control_column in (
                (seasonal, "seasonal"),
                (graph, "graph"),
            ):
                difference = joint["treated"] - joint[control_column]
                low, high = bootstrap_mean_interval(
                    difference.to_numpy(),
                    repetitions,
                    seed
                    + 1000 * model_index
                    + 100 * metric_index
                    + (1 if control_column == "graph" else 0),
                )
                rows.append(
                    {
                        "treated_model": treated,
                        "control_model": control_name,
                        "metric": metric,
                        "seasonal_weight": seasonal_weight,
                        "paired_folds": len(joint),
                        "difference_unit": unit,
                        "mean_scaled_difference": scale * difference.mean(),
                        "ci95_low_scaled": scale * low,
                        "ci95_high_scaled": scale * high,
                        "exact_sign_flip_p_two_sided": exact_sign_flip_pvalue(
                            difference.to_numpy()
                        ),
                        "treated_wins_folds": int((difference < 0).sum()),
                        "convex_loss_upper_bound_satisfied_all_folds": bound_ok,
                    }
                )
    return pd.DataFrame(rows)


def plot_monthly_wape(
    folds: pd.DataFrame, models: list[str], labels: dict[str, str], output: Path
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for model in models:
        selected = folds[folds["model_spec"].eq(model)].sort_values("target_month")
        if selected.empty:
            continue
        ax.plot(
            selected["target_month"],
            100.0 * selected["daily_wape"],
            marker="o",
            linewidth=1.8,
            label=labels.get(model, model),
        )
    ax.set_ylabel("Daily WAPE (%)")
    ax.set_xlabel("Holdout target month")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output, dpi=240)
    plt.close(fig)


def plot_ablation(summary: pd.DataFrame, models: list[str], output: Path) -> None:
    selected = summary[summary["model_spec"].isin(models)].copy()
    selected = selected.sort_values("mean_daily_wape_percent")
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(selected))
    lower = selected["mean_daily_wape_percent"] - selected["daily_wape_ci95_low_percent"]
    upper = selected["daily_wape_ci95_high_percent"] - selected["mean_daily_wape_percent"]
    ax.barh(y, selected["mean_daily_wape_percent"], color="#2563eb", alpha=0.85)
    ax.errorbar(
        selected["mean_daily_wape_percent"],
        y,
        xerr=np.vstack([lower, upper]),
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    ax.set_yticks(y, selected["paper_label"])
    ax.set_xlabel("Mean daily WAPE across holdout folds (%)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=240)
    plt.close(fig)


def plot_tuning_windows(tuning: pd.DataFrame, output: Path) -> None:
    tensor = tuning[tuning["model_family"].eq("graph_cp")].copy()
    best = (
        tensor.groupby(["train_days", "rank"], as_index=False)["mean_daily_wape"]
        .min()
        .sort_values(["rank", "train_days"])
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    for rank, group in best.groupby("rank"):
        ax.plot(
            group["train_days"],
            100.0 * group["mean_daily_wape"],
            marker="o",
            label=f"Rank {int(rank)}",
        )
    ax.set_xlabel("Training-window length (days)")
    ax.set_ylabel("Best tuning daily WAPE (%)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=240)
    plt.close(fig)


def computational_scaling(tuning: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    tensor = tuning[tuning["model_family"].eq("graph_cp")].copy()
    grouped = (
        tensor.groupby(["rank", "train_days"], as_index=False)["mean_runtime_seconds"]
        .median()
        .sort_values(["rank", "train_days"])
    )
    design = np.column_stack(
        [
            np.ones(len(grouped)),
            np.log(grouped["rank"].to_numpy(np.float64)),
            np.log(grouped["train_days"].to_numpy(np.float64)),
        ]
    )
    response = np.log(grouped["mean_runtime_seconds"].to_numpy(np.float64))
    coefficients, _, _, _ = np.linalg.lstsq(design, response, rcond=None)
    grouped["log_linear_fitted_runtime_seconds"] = np.exp(design @ coefficients)
    grouped.to_csv(output_dir / "computational_scaling_cells.csv", index=False)
    regression = pd.DataFrame(
        [
            {
                "intercept": coefficients[0],
                "rank_log_exponent": coefficients[1],
                "training_days_log_exponent": coefficients[2],
                "cells": len(grouped),
                "interpretation": "empirical 20-zone runtime scaling; not an asymptotic complexity proof",
            }
        ]
    )
    regression.to_csv(output_dir / "computational_scaling_regression.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    for rank, group in grouped.groupby("rank"):
        ax.plot(
            group["train_days"],
            group["mean_runtime_seconds"],
            marker="o",
            label=f"Rank {int(rank)}",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training-window length (days, log scale)")
    ax.set_ylabel("Median fit runtime (seconds, log scale)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "computational_runtime_scaling.png", dpi=240)
    plt.close(fig)
    return regression


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.evaluation_results)
    additional_frames = [
        pd.read_csv(path) for path in args.additional_results if path.exists()
    ]
    if additional_frames:
        raw = pd.concat([raw, *additional_frames], ignore_index=True)
    selected = pd.read_csv(args.selected_specs)
    selected["model_spec"] = selected.apply(spec_name, axis=1)
    selected = selected.drop_duplicates("model_spec")
    tensor_specs = selected["model_spec"].tolist()
    validate_evaluation(raw, tensor_specs, args.expected_folds, args.expected_seeds)
    label_lookup = dict(zip(selected["model_spec"], selected["spec_label"]))
    cp_label_names = {
        "primary_tuning_winner": "Graph CP",
        "best_unregularized": "Unregularized CP",
        "matched_spatial_only": "Spatial-only CP",
        "matched_temporal_only": "Temporal-only CP",
    }
    label_lookup = {
        model: cp_label_names.get(label, label)
        for model, label in label_lookup.items()
    }
    label_lookup.update(
        {
            f"hiercal365_{model}": f"Hierarchical {label}"
            for model, label in list(label_lookup.items())
        }
    )
    graph_selected = pd.read_csv(args.graph_selected_specs)
    graph_name_lookup = {
        "primary_daily_wape": "Graph calendar (strong)",
        "balanced_pareto": "Graph calendar (weak)",
        "no_graph_ablation": "Calendar ridge (graph alpha=0)",
    }
    graph_labels = {
        str(row.model_spec): graph_name_lookup.get(str(row.spec_label), str(row.spec_label))
        for row in graph_selected.itertuples(index=False)
    }
    label_lookup.update(graph_labels)
    weather_graph_selected = pd.read_csv(args.weather_graph_selected_specs)
    weather_graph_labels = {
        str(row.model_spec): "Weather-conditional "
        + graph_name_lookup.get(str(row.spec_label), str(row.spec_label)).lower()
        for row in weather_graph_selected.itertuples(index=False)
    }
    label_lookup.update(weather_graph_labels)
    seasonal_graph_selected = pd.read_csv(args.seasonal_graph_selected_specs)
    seasonal_graph_labels = {
        str(row.model_spec): {
            "primary_tuning_winner": "Seasonal--graph daily winner",
            "balanced_multiscale": "Seasonal--graph balanced",
            "pure_seasonal_ablation": "Pure seasonal (ensemble control)",
            "graph_only_ablation": "Strong graph (ensemble control)",
            "balanced_graph_only_ablation": "Weak graph (ensemble control)",
        }.get(str(row.spec_label), str(row.spec_label))
        for row in seasonal_graph_selected.itertuples(index=False)
    }
    label_lookup.update(seasonal_graph_labels)
    label_lookup.update(
        {
            f"sharecal365_{model}": f"Share-CP {label}"
            for model, label in list(label_lookup.items())
            if not model.startswith(("hiercal", "sharecal"))
        }
    )
    baseline_specs = raw.loc[
        raw["model_family"].isin(BASELINE_FAMILIES), "model_spec"
    ].unique()
    baseline_labels = {
        "weekday": "Weekday mean",
        "seasonal": "Seasonal YoY",
        "calendar": "Calendar ridge",
    }
    label_lookup.update(
        {
            model: next(
                label
                for prefix, label in baseline_labels.items()
                if model.startswith(prefix)
            )
            for model in baseline_specs
        }
    )
    folds = fold_level(raw)
    folds.to_csv(output_dir / "seed_averaged_fold_metrics.csv", index=False)
    summary = paper_summary(
        folds, label_lookup, args.bootstrap_repetitions, args.seed
    )
    summary.to_csv(output_dir / "paper_model_comparison.csv", index=False)
    primary = selected.loc[
        selected["spec_label"].eq("primary_tuning_winner"), "model_spec"
    ].iloc[0]
    comparison_primaries = [primary]
    hierarchical_primary = f"hiercal365_{primary}"
    if hierarchical_primary in set(folds["model_spec"]):
        comparison_primaries.append(hierarchical_primary)
    share_primary = f"sharecal365_{primary}"
    if share_primary in set(folds["model_spec"]):
        comparison_primaries.append(share_primary)
    for graph_label in ("primary_daily_wape", "balanced_pareto"):
        graph_models = graph_selected.loc[
            graph_selected["spec_label"].eq(graph_label), "model_spec"
        ]
        if not graph_models.empty and graph_models.iloc[0] in set(folds["model_spec"]):
            comparison_primaries.append(graph_models.iloc[0])
    for ensemble_label in ("primary_tuning_winner", "balanced_multiscale"):
        ensemble_models = seasonal_graph_selected.loc[
            seasonal_graph_selected["spec_label"].eq(ensemble_label), "model_spec"
        ]
        if not ensemble_models.empty and ensemble_models.iloc[0] in set(
            folds["model_spec"]
        ):
            comparison_primaries.append(ensemble_models.iloc[0])
    for graph_label in ("primary_daily_wape", "balanced_pareto"):
        graph_models = weather_graph_selected.loc[
            weather_graph_selected["spec_label"].eq(graph_label), "model_spec"
        ]
        if not graph_models.empty and graph_models.iloc[0] in set(folds["model_spec"]):
            comparison_primaries.append(graph_models.iloc[0])
    paired = pd.concat(
        [
            paired_comparisons(
                folds,
                comparison_primary,
                args.bootstrap_repetitions,
                args.seed + 50_000 + index * 100,
            )
            for index, comparison_primary in enumerate(comparison_primaries)
        ],
        ignore_index=True,
    )
    paired.to_csv(output_dir / "paired_primary_vs_baselines.csv", index=False)
    graph_ablation = pd.concat(
        [
            paired_graph_ablation(
                folds,
                graph_selected,
                "calendar_only",
                args.bootstrap_repetitions,
                args.seed + 70_000,
            ),
            paired_graph_ablation(
                folds,
                weather_graph_selected,
                "realized_weather_conditional",
                args.bootstrap_repetitions,
                args.seed + 80_000,
            ),
        ],
        ignore_index=True,
    )
    graph_ablation.to_csv(
        output_dir / "graph_regularization_paired_tests.csv", index=False
    )
    seasonal_graph_ablation = paired_seasonal_graph_ablation(
        folds,
        seasonal_graph_selected,
        args.bootstrap_repetitions,
        args.seed + 90_000,
    )
    seasonal_graph_ablation.to_csv(
        output_dir / "seasonal_graph_paired_tests.csv", index=False
    )
    tuning = pd.read_csv(args.tuning_summary)
    tuning[tuning["model_family"].eq("graph_cp")].head(50).to_csv(
        output_dir / "top_tuning_configurations.csv", index=False
    )
    seasonal_baseline = next(
        (model for model in baseline_specs if model.startswith("seasonal")), None
    )
    calendar_baseline = next(
        (model for model in baseline_specs if model.startswith("calendar")), None
    )
    graph_primary = graph_selected.loc[
        graph_selected["spec_label"].eq("primary_daily_wape"), "model_spec"
    ].iloc[0]
    ensemble_daily = seasonal_graph_selected.loc[
        seasonal_graph_selected["spec_label"].eq("primary_tuning_winner"),
        "model_spec",
    ].iloc[0]
    ensemble_balanced = seasonal_graph_selected.loc[
        seasonal_graph_selected["spec_label"].eq("balanced_multiscale"),
        "model_spec",
    ].iloc[0]
    models_to_plot = [
        model
        for model in [
            seasonal_baseline,
            ensemble_daily,
            ensemble_balanced,
            graph_primary,
            calendar_baseline,
            primary,
        ]
        if model is not None
    ]
    plot_monthly_wape(
        folds,
        models_to_plot,
        label_lookup,
        output_dir / "holdout_monthly_daily_wape.png",
    )
    plot_ablation(summary, models_to_plot, output_dir / "holdout_ablation_wape.png")
    plot_tuning_windows(tuning, output_dir / "tuning_rank_window_sensitivity.png")
    scaling = computational_scaling(tuning, output_dir)
    audit = {
        "expected_folds": args.expected_folds,
        "expected_seeds": args.expected_seeds,
        "tensor_specs": tensor_specs,
        "primary_spec": primary,
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "paired_test": "exact fold-level sign-flip randomization test",
        "weather_models_are_retrospective_conditional": True,
        "seasonal_graph_convex_loss_bound_verified": bool(
            seasonal_graph_ablation[
                "convex_loss_upper_bound_satisfied_all_folds"
            ].all()
        ),
        "all_evaluation_complete": True,
        "empirical_rank_runtime_exponent": float(scaling.iloc[0]["rank_log_exponent"]),
        "empirical_training_days_runtime_exponent": float(
            scaling.iloc[0]["training_days_log_exponent"]
        ),
    }
    (output_dir / "paper_results_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print("\nPaired comparisons\n", paired.to_string(index=False))


if __name__ == "__main__":
    main()
