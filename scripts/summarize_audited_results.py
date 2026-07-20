#!/usr/bin/env python3
"""Combine audited experiment outputs into one comparison table."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    return parser.parse_args()


def main() -> None:
    root = parse_args().output_root.expanduser().resolve()
    rows = []

    seasonal = pd.read_csv(
        root / "audited_seasonal_baseline" / "february_2025_counterfactual.csv"
    ).iloc[0]
    rows.append(
        {
            "model": "seasonal_ratio",
            "status": "primary benchmark",
            "training_period": "historical seasonal baseline; December 2024 calibration",
            "uses_post_policy_training_data": False,
            "predicted_february_trips": seasonal["predicted_trips"],
            "observed_february_trips": seasonal["actual_trips"],
            "difference_predicted_minus_observed": seasonal[
                "error_predicted_minus_actual"
            ],
            "percent_difference": seasonal["signed_percentage_error"],
            "validation": f"11 placebo months; MAPE={seasonal['placebo_mape']:.3f}%",
        }
    )

    regularized = pd.read_csv(
        root
        / "audited_prepolicy_rank12_regularized_tuned"
        / "final_result_rank12.csv"
    ).iloc[0]
    rows.append(
        {
            "model": "regularized_cp_rank12_alpha_1e-4",
            "status": "numerically screened sensitivity; backtest pending",
            "training_period": regularized["Training period"],
            "uses_post_policy_training_data": False,
            "predicted_february_trips": regularized[
                "Predicted February 2025 without congestion pricing"
            ],
            "observed_february_trips": regularized[
                "Observed February 2025 with congestion pricing"
            ],
            "difference_predicted_minus_observed": regularized[
                "Difference = Predicted - Observed"
            ],
            "percent_difference": regularized["Percent difference"],
            "validation": "stable finite fit; historical tensor backtest pending",
        }
    )

    tensor = pd.read_csv(
        root / "audited_prepolicy_rank12_hour_of_week" / "final_result_rank12.csv"
    ).iloc[0]
    rows.append(
        {
            "model": "nonnegative_cp_rank12",
            "status": "diagnostic; backtest pending",
            "training_period": tensor["Training period"],
            "uses_post_policy_training_data": False,
            "predicted_february_trips": tensor[
                "Predicted February 2025 without congestion pricing"
            ],
            "observed_february_trips": tensor[
                "Observed February 2025 with congestion pricing"
            ],
            "difference_predicted_minus_observed": tensor[
                "Difference = Predicted - Observed"
            ],
            "percent_difference": tensor["Percent difference"],
            "validation": "optimization converged; historical tensor backtest pending",
        }
    )

    aiii = pd.read_csv(
        root / "audited_prepolicy_aiii_rank12" / "AIII_final_report.csv"
    ).iloc[0]
    rows.append(
        {
            "model": "daily_coarse_to_fine_cp_rank12",
            "status": "primary model; backtest pending",
            "training_period": "December 1, 2024 through January 4, 2025",
            "uses_post_policy_training_data": False,
            "predicted_february_trips": aiii[
                "predicted_february_without_congestion_pricing"
            ],
            "observed_february_trips": aiii[
                "observed_february_with_congestion_pricing"
            ],
            "difference_predicted_minus_observed": aiii[
                "difference_predicted_minus_observed"
            ],
            "percent_difference": aiii["percent_difference"],
            "validation": "mass conserved; historical tensor backtest pending",
        }
    )

    aggregation_root = root.parent / "sparsity_aggregation" / "outputs"
    aggregated = pd.read_csv(
        aggregation_root
        / "audited_aggregated_20zone_tensor"
        / "aggregated_20zone_final_result.csv"
    ).iloc[0]
    ntc = pd.read_csv(
        aggregation_root
        / "audited_20zone_nonnegative_tensor_completion"
        / "ntc_20zone_counterfactual_summary.csv"
    ).iloc[0]
    poisson = pd.read_csv(
        aggregation_root
        / "audited_20zone_poisson_tensor_completion"
        / "poisson_20zone_counterfactual_summary.csv"
    ).iloc[0]
    for model_name, status, result in (
        ("aggregated_20zone_cp_rank12", "sensitivity", aggregated),
        ("aggregated_20zone_ntc_rank12", "sensitivity", ntc),
        ("aggregated_20zone_poisson_rank12", "sensitivity", poisson),
    ):
        rows.append(
            {
                "model": model_name,
                "status": status,
                "training_period": "December 1, 2024 through January 4, 2025",
                "uses_post_policy_training_data": False,
                "predicted_february_trips": result[
                    "predicted_february_without_congestion_pricing"
                ],
                "observed_february_trips": result[
                    "observed_february_with_congestion_pricing"
                ],
                "difference_predicted_minus_observed": result[
                    "difference_predicted_minus_observed"
                ],
                "percent_difference": result["percent_difference"],
                "validation": "nonnegative finite prediction; historical tensor backtest pending",
            }
        )

    destination = root / "audited_results_summary.csv"
    pd.DataFrame(rows).to_csv(destination, index=False)
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
