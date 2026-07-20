#!/usr/bin/env python3
"""Tune or evaluate graph-regularized calendar OD regression."""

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
        default=REPO_DIR / "data" / "processed" / "daily_od_20zone_2022_2025.parquet",
    )
    parser.add_argument("--target-start", default="2023-02")
    parser.add_argument("--target-end", default="2023-12")
    parser.add_argument("--train-days", type=int, default=365)
    parser.add_argument("--spatial-alphas", nargs="+", type=float, default=[0, 0.01, 0.1, 1, 10, 100, 1000])
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--weather-csv", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_graph_calendar_tuning_20zone",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    daily = pd.read_parquet(args.daily_cache)
    daily["date"] = pd.to_datetime(daily["date"])
    weather = pd.read_csv(args.weather_csv) if args.weather_csv is not None else None
    prefix = "weather_graph_calendar" if weather is not None else "graph_calendar"
    targets = rolling.inclusive_months(args.target_start, args.target_end)
    results = []
    diagnostic_rows = []
    for target in targets:
        window = rolling.make_backtest_window(target, args.train_days)
        actual, _ = rolling.dense_actual(
            daily, window.target_start, window.target_end_exclusive, 20
        )
        for alpha in args.spatial_alphas:
            started = time.perf_counter()
            prediction, _, diagnostics = rolling.graph_calendar_ridge_baseline(
                daily, window, 20, alpha, ridge=args.ridge, weather=weather
            )
            runtime = time.perf_counter() - started
            name = f"{prefix}_s{alpha:g}_w{args.train_days}"
            metrics = rolling.forecast_metrics(actual, prediction)
            results.append(
                {
                    "model_name": name,
                    "model_spec": name,
                    "model_family": (
                        "weather_graph_calendar_ridge"
                        if weather is not None
                        else "graph_calendar_ridge"
                    ),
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
                    "train_days": args.train_days,
                    "seed": 0,
                    "iterations": 0,
                    "recency_half_life_days": 0.0,
                    "runtime_seconds": runtime,
                    **metrics,
                }
            )
            diagnostic_rows.append(
                {"model_spec": name, "target_month": target, **diagnostics}
            )
            print(
                f"{target} alpha={alpha:g}: daily_WAPE={metrics['daily_wape']:.4f}, "
                f"OD_WAPE={metrics['od_wape']:.4f}",
                flush=True,
            )
    frame = pd.DataFrame(results)
    frame.to_csv(output_dir / "fold_results.csv", index=False)
    summary = (
        frame.groupby(
            ["model_spec", "model_family", "spatial_alpha", "train_days"],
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
    pd.DataFrame(diagnostic_rows).to_csv(
        output_dir / "graph_spectral_diagnostics.csv", index=False
    )
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_months": targets,
        "train_days": args.train_days,
        "spatial_alphas": args.spatial_alphas,
        "ridge": args.ridge,
        "weather_csv": str(args.weather_csv.resolve()) if args.weather_csv else None,
        "conditional_on_realized_weather": bool(args.weather_csv),
        "fits": len(frame),
        "leakage_flags": int(frame["uses_target_outcomes_for_training"].sum()),
        "selection_endpoint": "mean_daily_wape; mean_od_wape tie breaker",
    }
    (output_dir / "run_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print("\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
