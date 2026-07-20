#!/usr/bin/env python3
"""Merge independently checkpointed rolling-backtest shards."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import rolling_tensor_backtest as rolling


REPO_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_rolling_tuning_20zone_complete",
    )
    parser.add_argument("--expected-cp-fits", type=int, default=None)
    parser.add_argument("--expected-targets", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = []
    input_rows = {}
    for path in args.inputs:
        frame = pd.read_csv(path)
        frames.append(frame)
        input_rows[str(path.resolve())] = len(frame)
    combined = pd.concat(frames, ignore_index=True)
    key = ["model_name", "target_month", "train_days", "seed", "iterations"]
    duplicate_mask = combined.duplicated(key, keep=False)
    conflicting = []
    if duplicate_mask.any():
        for _, group in combined[duplicate_mask].groupby(key, dropna=False):
            scientific_columns = [
                "actual_total",
                "predicted_total",
                "total_percent_error",
                "daily_wape",
                "origin_wape",
                "destination_wape",
                "od_wape",
                "poisson_deviance_per_trip",
            ]
            reference = group.iloc[0][scientific_columns].to_numpy(np.float64)
            consistent = all(
                np.allclose(
                    row[scientific_columns].to_numpy(np.float64),
                    reference,
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=True,
                )
                for _, row in group.iloc[1:].iterrows()
            )
            if not consistent:
                conflicting.append(group[key].iloc[0].to_dict())
    if conflicting:
        raise ValueError(f"conflicting duplicate results: {conflicting[:10]}")
    combined = combined.drop_duplicates(key, keep="first").sort_values(
        ["target_month", "train_days", "model_family", "model_name"]
    )
    cp_fits = int(combined["model_family"].eq("graph_cp").sum())
    targets = int(combined["target_month"].nunique())
    if args.expected_cp_fits is not None and cp_fits != args.expected_cp_fits:
        raise ValueError(f"expected {args.expected_cp_fits} CP fits, found {cp_fits}")
    if args.expected_targets is not None and targets != args.expected_targets:
        raise ValueError(f"expected {args.expected_targets} targets, found {targets}")
    if combined["uses_target_outcomes_for_training"].astype(str).str.lower().eq("true").any():
        raise ValueError("a shard reports target-outcome leakage")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output_dir / "fold_results.csv", index=False)
    rolling.aggregate_summary(combined).to_csv(
        args.output_dir / "model_summary.csv", index=False
    )
    rolling.configuration_summary(combined).to_csv(
        args.output_dir / "configuration_summary.csv", index=False
    )
    audit = {
        "merged_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": input_rows,
        "input_rows": sum(input_rows.values()),
        "deduplicated_rows": len(combined),
        "duplicates_removed": sum(input_rows.values()) - len(combined),
        "cp_fits": cp_fits,
        "targets": targets,
        "target_months": sorted(combined["target_month"].unique().tolist()),
        "leakage_flags": 0,
    }
    (args.output_dir / "merge_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
