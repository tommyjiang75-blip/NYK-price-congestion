#!/usr/bin/env python3
"""Audit the role of zero clipping in frozen graph-calendar forecasts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import rolling_tensor_backtest as rolling


REPO_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--daily-cache", type=Path,
        default=REPO_DIR / "data/processed/daily_od_20zone_2022_2025.parquet",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=REPO_DIR / "outputs/audited_graph_clipping",
    )
    args = parser.parse_args()
    daily = pd.read_parquet(args.daily_cache)
    daily["date"] = pd.to_datetime(daily["date"])
    historical = pd.read_csv(
        REPO_DIR / "outputs/audited_graph_calendar_evaluation_20zone/fold_results.csv"
    )
    policy = pd.read_csv(
        REPO_DIR / "outputs/audited_selected_policy_tensor/policy_counterfactual_comparison.csv"
    )
    rows = []
    targets = rolling.inclusive_months("2024-02", "2024-12") + ["2025-02"]
    for target in targets:
        window = rolling.make_backtest_window(target, 365)
        for alpha in (0.0, 0.1, 1.0):
            spec = f"graph_calendar_s{alpha:g}_w365"
            prediction, _, diagnostics = rolling.graph_calendar_ridge_baseline(
                daily, window, 20, alpha, ridge=1.0
            )
            archived = policy if target == "2025-02" else historical[
                historical["target_month"].eq(target)
            ]
            expected = archived.loc[archived["model_spec"].eq(spec), "predicted_total"].item()
            np.testing.assert_allclose(prediction.sum(), expected, rtol=1e-10, atol=1e-5)
            np.testing.assert_allclose(
                diagnostics["raw_prediction_total"] + diagnostics["clipping_added_trips"],
                prediction.sum(), rtol=1e-12, atol=1e-6,
            )
            if diagnostics["raw_total_invariance_max_abs_error"] > 1e-5:
                raise AssertionError("Graph penalty changed the unclipped daily total")
            rows.append({
                "target_month": target, "model_spec": spec,
                "cutoff": window.cutoff,
                "training_start": window.training_start,
                "training_end_exclusive": window.training_end_exclusive,
                "target_start": window.target_start,
                "target_end_exclusive": window.target_end_exclusive,
                "uses_target_outcomes_for_training": False,
                "predicted_total": float(prediction.sum()),
                "clipping_percent_of_prediction": (
                    100 * diagnostics["clipping_added_trips"] / prediction.sum()
                ),
                **diagnostics,
            })
    frame = pd.DataFrame(rows)
    summary = frame[frame["target_month"].ne("2025-02")].groupby(
        "spatial_alpha", as_index=False
    ).agg(
        folds=("target_month", "nunique"),
        mean_negative_cell_percent=("raw_negative_prediction_fraction", lambda x: 100 * x.mean()),
        mean_clipping_percent=("clipping_percent_of_prediction", "mean"),
        max_raw_daily_invariance_error=("raw_total_invariance_max_abs_error", "max"),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "fold_diagnostics.csv", index=False)
    summary.to_csv(args.output_dir / "historical_summary.csv", index=False)
    audit = {
        "diagnostic_only": True,
        "models_retuned": False,
        "historical_origins": targets[:-1],
        "policy_origin": targets[-1],
        "ridge": 1.0,
        "spatial_alphas": [0.0, 0.1, 1.0],
        "fits": len(frame),
        "all_totals_match_frozen_predictions": True,
        "all_raw_daily_totals_invariant_within_1e_minus_5_trips": True,
        "identity": "clipped_total = raw_total + absolute_negative_mass",
    }
    (args.output_dir / "run_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(frame[frame["target_month"].eq("2025-02")][[
        "spatial_alpha", "raw_prediction_total", "clipping_added_trips", "predicted_total"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
