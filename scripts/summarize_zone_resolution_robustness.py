#!/usr/bin/env python3
"""Summarize frozen 20-zone and 265-zone CP robustness experiments."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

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


def exact_sign_flip_pvalue(differences: np.ndarray) -> float:
    differences = np.asarray(differences, dtype=np.float64)
    observed = abs(float(differences.mean()))
    signs = np.asarray(
        list(itertools.product((-1.0, 1.0), repeat=len(differences))),
        dtype=np.float64,
    )
    permuted = np.abs((signs * differences[None, :]).mean(axis=1))
    return float(np.mean(permuted >= observed - 1e-15))


def bootstrap_mean_interval(
    differences: np.ndarray, seed: int, draws: int = 10_000
) -> tuple[float, float]:
    differences = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.choice(differences, size=(draws, len(differences)), replace=True)
    lower, upper = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    return float(lower), float(upper)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation-20",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_rolling_evaluation_20zone"
        / "fold_results.csv",
    )
    parser.add_argument(
        "--evaluation-265",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_rolling_evaluation_265zone"
        / "fold_results.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_zone_resolution_robustness",
    )
    parser.add_argument(
        "--model-specs",
        nargs="+",
        default=["cp_r12_s0.1_t1_w365", "cp_r12_s0_t0_w365"],
    )
    return parser.parse_args()


def validate(frame: pd.DataFrame, zone_level: int, seeds: int, specs: list[str]) -> None:
    selected = frame[
        frame["zone_level"].eq(zone_level) & frame["model_spec"].isin(specs)
    ]
    counts = selected.groupby("model_spec").agg(
        rows=("target_month", "size"),
        folds=("target_month", "nunique"),
        seeds=("seed", "nunique"),
    )
    expected_rows = 11 * seeds
    good = (
        len(counts) == len(specs)
        and counts["rows"].eq(expected_rows).all()
        and counts["folds"].eq(11).all()
        and counts["seeds"].eq(seeds).all()
    )
    if not good:
        raise ValueError(
            f"incomplete {zone_level}-zone evaluation; expected 11 folds x {seeds} seeds\n{counts}"
        )


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_20 = pd.read_csv(args.evaluation_20)
    frame_265 = pd.read_csv(args.evaluation_265)
    validate(frame_20, 20, 5, args.model_specs)
    validate(frame_265, 265, 3, args.model_specs)
    selected = pd.concat([frame_20, frame_265], ignore_index=True)
    selected = selected[
        selected["model_spec"].isin(args.model_specs)
        & selected["model_family"].eq("graph_cp")
    ]
    if selected["uses_target_outcomes_for_training"].astype(str).str.lower().eq("true").any():
        raise ValueError("resolution robustness contains a target-leakage flag")
    folds = (
        selected.groupby(
            ["zone_level", "model_spec", "target_month"], as_index=False
        )[METRICS]
        .mean()
        .sort_values(["model_spec", "zone_level", "target_month"])
    )
    folds.to_csv(output_dir / "seed_averaged_fold_metrics.csv", index=False)
    summary = (
        folds.groupby(["zone_level", "model_spec"], as_index=False)
        .agg(
            folds=("target_month", "nunique"),
            mean_absolute_total_percent_error=(
                "total_percent_error", lambda values: values.abs().mean()
            ),
            mean_daily_wape=("daily_wape", "mean"),
            mean_origin_wape=("origin_wape", "mean"),
            mean_destination_wape=("destination_wape", "mean"),
            mean_od_wape=("od_wape", "mean"),
            mean_poisson_deviance_per_trip=("poisson_deviance_per_trip", "mean"),
            mean_runtime_seconds=("runtime_seconds", "mean"),
        )
        .sort_values(["model_spec", "zone_level"])
    )
    summary.to_csv(output_dir / "model_summary.csv", index=False)
    pivot = summary.pivot(index="model_spec", columns="zone_level")
    ratios = []
    for spec in args.model_specs:
        ratios.append(
            {
                "model_spec": spec,
                "runtime_ratio_265_over_20": float(
                    pivot.loc[spec, ("mean_runtime_seconds", 265)]
                    / pivot.loc[spec, ("mean_runtime_seconds", 20)]
                ),
                "daily_wape_difference_265_minus_20_percentage_points": float(
                    100.0
                    * (
                        pivot.loc[spec, ("mean_daily_wape", 265)]
                        - pivot.loc[spec, ("mean_daily_wape", 20)]
                    )
                ),
            }
        )
    pd.DataFrame(ratios).to_csv(output_dir / "resolution_differences.csv", index=False)
    paired_tests = []
    for spec_index, spec in enumerate(args.model_specs):
        comparison = folds[folds["model_spec"].eq(spec)].pivot(
            index="target_month", columns="zone_level", values="daily_wape"
        )
        if list(comparison.columns) != [20, 265] or len(comparison) != 11:
            raise ValueError(f"incomplete paired resolution comparison for {spec}")
        differences = 100.0 * (
            comparison[265].to_numpy() - comparison[20].to_numpy()
        )
        ci_lower, ci_upper = bootstrap_mean_interval(
            differences, seed=20_260_720 + spec_index
        )
        paired_tests.append(
            {
                "model_spec": spec,
                "folds": len(differences),
                "mean_daily_wape_difference_265_minus_20_percentage_points": float(
                    differences.mean()
                ),
                "bootstrap_95_ci_lower": ci_lower,
                "bootstrap_95_ci_upper": ci_upper,
                "months_265_lower_daily_wape": int(np.sum(differences < 0)),
                "exact_sign_flip_pvalue": exact_sign_flip_pvalue(differences),
            }
        )
    pd.DataFrame(paired_tests).to_csv(
        output_dir / "resolution_paired_tests.csv", index=False
    )
    audit = {
        "zone_levels": [20, 265],
        "target_months": sorted(folds["target_month"].unique().tolist()),
        "seeds": {"20": 5, "265": 3},
        "model_specs": args.model_specs,
        "complete": True,
        "interpretation": "native-resolution spatial WAPEs are not directly comparable because the cell supports differ",
    }
    (output_dir / "run_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    if not np.isfinite(summary.select_dtypes(include=["number"]).to_numpy()).all():
        raise ValueError("resolution summary contains nonfinite values")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
