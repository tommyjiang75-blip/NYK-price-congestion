#!/usr/bin/env python3
"""Evaluate hierarchical calendar-total plus graph-CP daily OD shares."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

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
        "--daily-cache",
        type=Path,
        default=REPO_DIR / "data" / "processed" / "daily_od_20zone_2022_2025.parquet",
    )
    parser.add_argument("--target-start", default="2023-02")
    parser.add_argument("--target-end", default="2023-12")
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303, 404, 505])
    parser.add_argument("--calibration-train-days", type=int, default=365)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_share_tensor_evaluation_20zone",
    )
    parser.add_argument("--checkpoint-every", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    daily = pd.read_parquet(args.daily_cache)
    daily["date"] = pd.to_datetime(daily["date"])
    specs = pd.read_csv(args.selected_specs).drop_duplicates(
        ["rank", "spatial_alpha", "temporal_alpha", "train_days", "iterations"]
    )
    targets = rolling.inclusive_months(args.target_start, args.target_end)
    results, completed = rolling.existing_result_keys(output_dir / "fold_results.csv")
    planned = len(specs) * len(targets) * len(args.seeds)
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_specs": str(args.selected_specs.resolve()),
        "target_start": args.target_start,
        "target_end": args.target_end,
        "seeds": args.seeds,
        "calibration_train_days": args.calibration_train_days,
        "planned_fits": planned,
        "training_outcome": "daily OD shares summing to one",
        "forecast_total": "365-day calendar ridge",
        "selection_uses_only_2023_tuning_results": True,
    }
    (output_dir / "run_configuration.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    runs = 0
    for target in targets:
        actual_window = rolling.make_backtest_window(
            target, int(specs.iloc[0]["train_days"])
        )
        actual, target_dates = rolling.dense_actual(
            daily,
            actual_window.target_start,
            actual_window.target_end_exclusive,
            n_zones=20,
        )
        calibration_window = rolling.make_backtest_window(
            target, args.calibration_train_days
        )
        calendar_prediction, _ = rolling.calendar_ridge_baseline(
            daily, calibration_window, 20, ridge=1.0
        )
        for _, spec in specs.iterrows():
            window = rolling.make_backtest_window(target, int(spec["train_days"]))
            tensor = rolling.sparse_training_tensor(
                daily, window, 20, normalize_daily_shares=True
            )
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
                name = f"sharecal{args.calibration_train_days}_{config.name}"
                model_spec = f"sharecal{args.calibration_train_days}_{config.spec_name}"
                key = (name, target, config.train_days, config.seed, config.iterations)
                if key in completed:
                    continue
                fit = rolling.fit_graph_cp(tensor, config)
                share_prediction = rolling.predict_cp(
                    fit, tensor, target_dates, config.recency_half_life_days
                )
                prediction = rolling.calibrate_daily_totals(
                    share_prediction, calendar_prediction
                )
                results.append(
                    rolling.result_row(
                        name,
                        model_spec,
                        "hierarchical_share_cp",
                        window,
                        config,
                        rolling.forecast_metrics(actual, prediction),
                        "20",
                        fit.runtime_seconds,
                        initial_loss=fit.initial_loss,
                        final_loss=fit.final_loss,
                        graph_edges=fit.graph_edges,
                    )
                )
                completed.add(key)
                runs += 1
                print(f"[{runs}/{planned}] {target} {name}", flush=True)
                if runs % args.checkpoint_every == 0:
                    rolling.checkpoint(results, output_dir)
    rolling.checkpoint(results, output_dir)
    audit["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    audit["completed_rows"] = len(results)
    (output_dir / "run_configuration.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
