#!/usr/bin/env python3
"""Tune or evaluate a leakage-free seasonal--graph convex ensemble."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import rolling_tensor_backtest as rolling


REPO_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--daily-cache",
        type=Path,
        default=REPO_DIR / "data" / "processed" / "daily_od_20zone_2021_2025.parquet",
    )
    parser.add_argument("--target-start", default="2023-02")
    parser.add_argument("--target-end", default="2023-12")
    parser.add_argument("--train-days", type=int, default=365)
    parser.add_argument(
        "--spatial-alphas", nargs="+", type=float, default=[0.0, 0.1, 1.0]
    )
    parser.add_argument(
        "--seasonal-weights",
        nargs="+",
        type=float,
        default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    )
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument(
        "--selected-specs",
        type=Path,
        default=None,
        help="Optional frozen selected_specs.csv; overrides alpha/weight grids.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_seasonal_graph_tuning_20zone",
    )
    args = parser.parse_args()
    if any(alpha < 0 for alpha in args.spatial_alphas):
        parser.error("spatial alphas must be nonnegative")
    if any(weight < 0 or weight > 1 for weight in args.seasonal_weights):
        parser.error("seasonal weights must be in [0, 1]")
    return args


def specification_name(alpha: float, seasonal_weight: float, train_days: int) -> str:
    return f"seasonal_graph_s{alpha:g}_q{seasonal_weight:g}_w{train_days}"


def requested_specs(args: argparse.Namespace) -> list[tuple[float, float, str]]:
    if args.selected_specs is None:
        return [
            (
                alpha,
                weight,
                specification_name(alpha, weight, args.train_days),
            )
            for alpha in args.spatial_alphas
            for weight in args.seasonal_weights
            if weight < 1.0 or alpha == args.spatial_alphas[0]
        ]
    selected = pd.read_csv(args.selected_specs)
    required = {"model_spec", "spatial_alpha", "seasonal_weight"}
    if not required.issubset(selected.columns):
        raise ValueError(f"selected specifications need columns {sorted(required)}")
    return [
        (float(row.spatial_alpha), float(row.seasonal_weight), str(row.model_spec))
        for row in selected.itertuples(index=False)
    ]


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    daily = pd.read_parquet(args.daily_cache)
    daily["date"] = pd.to_datetime(daily["date"])
    specs = requested_specs(args)
    targets = rolling.inclusive_months(args.target_start, args.target_end)
    results = []
    component_diagnostics = []
    for target in targets:
        window = rolling.make_backtest_window(target, args.train_days)
        actual, _ = rolling.dense_actual(
            daily, window.target_start, window.target_end_exclusive, 20
        )
        seasonal_result = rolling.seasonal_yoy_baseline(daily, window, 20)
        if seasonal_result is None:
            raise ValueError(
                f"seasonal forecast unavailable for {target}; extend historical cache"
            )
        seasonal_prediction, _ = seasonal_result
        graph_by_alpha = {}
        graph_runtime = {}
        for alpha in sorted({alpha for alpha, _, _ in specs}):
            started = time.perf_counter()
            graph_prediction, _, diagnostics = rolling.graph_calendar_ridge_baseline(
                daily,
                window,
                20,
                spatial_alpha=alpha,
                ridge=args.ridge,
            )
            graph_by_alpha[alpha] = graph_prediction
            graph_runtime[alpha] = time.perf_counter() - started
            component_diagnostics.append(
                {"target_month": target, "spatial_alpha": alpha, **diagnostics}
            )
        for alpha, seasonal_weight, name in specs:
            prediction = rolling.convex_forecast_ensemble(
                seasonal_prediction,
                graph_by_alpha[alpha],
                seasonal_weight,
            )
            metrics = rolling.forecast_metrics(actual, prediction)
            results.append(
                {
                    "model_name": name,
                    "model_spec": name,
                    "model_family": "seasonal_graph_ensemble",
                    "zone_level": 20,
                    "target_month": target,
                    "cutoff": window.cutoff,
                    "training_start": window.training_start,
                    "training_end_exclusive": window.training_end_exclusive,
                    "target_start": window.target_start,
                    "target_end_exclusive": window.target_end_exclusive,
                    "uses_target_outcomes_for_training": False,
                    "rank": 0,
                    "spatial_alpha": alpha,
                    "temporal_alpha": 0.0,
                    "seasonal_weight": seasonal_weight,
                    "graph_weight": 1.0 - seasonal_weight,
                    "train_days": args.train_days,
                    "seed": 0,
                    "iterations": 0,
                    "recency_half_life_days": 0.0,
                    "runtime_seconds": graph_runtime[alpha],
                    **metrics,
                }
            )
        print(f"completed {target}: {len(specs)} frozen/grid specifications", flush=True)

    frame = pd.DataFrame(results)
    frame.to_csv(output_dir / "fold_results.csv", index=False)
    summary = (
        frame.groupby(
            [
                "model_spec",
                "model_family",
                "spatial_alpha",
                "seasonal_weight",
                "graph_weight",
                "train_days",
            ],
            as_index=False,
        )
        .agg(
            folds=("target_month", "nunique"),
            mean_daily_wape=("daily_wape", "mean"),
            mean_absolute_total_percent_error=(
                "total_percent_error", lambda values: values.abs().mean()
            ),
            mean_origin_wape=("origin_wape", "mean"),
            mean_destination_wape=("destination_wape", "mean"),
            mean_od_wape=("od_wape", "mean"),
            mean_poisson_deviance_per_trip=("poisson_deviance_per_trip", "mean"),
            mean_runtime_seconds=("runtime_seconds", "mean"),
        )
        .sort_values(["mean_daily_wape", "mean_od_wape"])
    )
    summary.to_csv(output_dir / "configuration_summary.csv", index=False)
    pd.DataFrame(component_diagnostics).to_csv(
        output_dir / "graph_component_diagnostics.csv", index=False
    )
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_cache": str(args.daily_cache.resolve()),
        "data_min_date": str(daily["date"].min().date()),
        "data_max_date": str(daily["date"].max().date()),
        "target_months": targets,
        "selected_specs_input": (
            str(args.selected_specs.resolve()) if args.selected_specs else None
        ),
        "fits": len(frame),
        "leakage_flags": int(frame["uses_target_outcomes_for_training"].sum()),
        "convex_ensemble": True,
        "selection_endpoint": "mean daily WAPE; OD WAPE tie breaker",
    }
    (output_dir / "run_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
