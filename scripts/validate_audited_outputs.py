#!/usr/bin/env python3
"""Validate provenance and numerical invariants of audited result files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    return parser.parse_args()


def main() -> None:
    repo = parse_args().repo_root.expanduser().resolve()
    outputs = repo / "outputs"
    aggregation = repo / "sparsity_aggregation" / "outputs"
    checks: list[dict[str, object]] = []

    def record(name: str, value: object, passed: bool) -> None:
        checks.append({"check": name, "value": value, "passed": bool(passed)})

    seasonal = pd.read_csv(
        outputs / "audited_seasonal_baseline" / "february_2025_counterfactual.csv"
    ).iloc[0]
    placebos = pd.read_csv(
        outputs / "audited_seasonal_baseline" / "prepolicy_placebo_metrics.csv"
    )
    record(
        "seasonal excludes post-policy training",
        seasonal["training_uses_post_policy_data"],
        not bool(seasonal["training_uses_post_policy_data"]),
    )
    record("seasonal has 11 placebo months", len(placebos), len(placebos) == 11)

    tensor = pd.read_csv(
        outputs
        / "audited_prepolicy_rank12_hour_of_week"
        / "final_result_rank12.csv"
    ).iloc[0]
    record(
        "tensor uses stable forecast",
        tensor["Forecast method"],
        tensor["Forecast method"] == "hour-of-week",
    )
    record(
        "tensor training ends pre-policy",
        tensor["Training period"],
        "January 4, 2025" in tensor["Training period"],
    )

    regularized = pd.read_csv(
        outputs
        / "audited_prepolicy_rank12_regularized_tuned"
        / "final_result_rank12.csv"
    ).iloc[0]
    regularized_prediction = float(
        regularized["Predicted February 2025 without congestion pricing"]
    )
    record(
        "tuned regularized forecast is finite",
        regularized_prediction,
        np.isfinite(regularized_prediction) and regularized_prediction > 0,
    )
    record(
        "tuned regularized weights are recorded",
        f"{regularized['alpha_spatial']}, {regularized['alpha_temporal']}",
        np.isclose(float(regularized["alpha_spatial"]), 1e-4)
        and np.isclose(float(regularized["alpha_temporal"]), 1e-4),
    )

    aiii = pd.read_csv(
        outputs / "audited_prepolicy_aiii_rank12" / "stage_training_diagnostics.csv"
    ).iloc[0]
    record(
        "AIII excludes post-policy distributions",
        aiii["distribution_used_prepolicy_only"],
        bool(aiii["distribution_used_prepolicy_only"]),
    )
    record(
        "AIII conserves mass",
        aiii["february_total_error"],
        abs(float(aiii["february_total_error"])) < 1e-6,
    )

    aggregated = pd.read_csv(
        aggregation
        / "audited_aggregated_20zone_tensor"
        / "aggregated_20zone_final_result.csv"
    ).iloc[0]
    record(
        "20-zone groups do not mix CRZ status",
        aggregated["any_group_mixes_crz_and_non_crz_zones"],
        not bool(aggregated["any_group_mixes_crz_and_non_crz_zones"]),
    )

    ntc = pd.read_csv(
        aggregation
        / "audited_20zone_nonnegative_tensor_completion"
        / "ntc_20zone_counterfactual_summary.csv"
    ).iloc[0]
    poisson = pd.read_csv(
        aggregation
        / "audited_20zone_poisson_tensor_completion"
        / "poisson_20zone_counterfactual_summary.csv"
    ).iloc[0]
    record(
        "NTC has no negative predictions",
        ntc["number_of_negative_predicted_entries"],
        int(ntc["number_of_negative_predicted_entries"]) == 0,
    )
    record(
        "Poisson has no negative rates",
        poisson["number_of_negative_predicted_entries"],
        int(poisson["number_of_negative_predicted_entries"]) == 0,
    )

    observed_values = np.array(
        [
            seasonal["actual_trips"],
            tensor["Observed February 2025 with congestion pricing"],
            aggregated["observed_february_with_congestion_pricing"],
            ntc["observed_february_with_congestion_pricing"],
            poisson["observed_february_with_congestion_pricing"],
        ],
        dtype=float,
    )
    record(
        "observed totals agree across models",
        float(observed_values.max() - observed_values.min()),
        np.allclose(observed_values, observed_values[0]),
    )

    result = pd.DataFrame(checks)
    destination = outputs / "audited_validation_checks.csv"
    result.to_csv(destination, index=False)
    print(result.to_string(index=False))
    if not result["passed"].all():
        raise SystemExit("One or more audited-output checks failed")


if __name__ == "__main__":
    main()
