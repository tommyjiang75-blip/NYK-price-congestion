#!/usr/bin/env python3
"""Evaluate frozen tensor specifications on untouched holdout months."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


REPO_DIR = Path(__file__).resolve().parents[1]
BACKTEST_SCRIPT = REPO_DIR / "scripts" / "rolling_tensor_backtest.py"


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
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_rolling_evaluation_20zone",
    )
    parser.add_argument("--target-start", default="2024-02")
    parser.add_argument("--target-end", default="2024-12")
    parser.add_argument("--zone-level", choices=("20", "265"), default="20")
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument(
        "--spec-labels",
        nargs="+",
        default=None,
        help="Optional subset of labels from selected_specs.csv.",
    )
    parser.add_argument("--seeds", nargs="+", default=["101", "202", "303", "404", "505"])
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument(
        "--include-calibrated-cp",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = pd.read_csv(args.selected_specs)
    if args.spec_labels:
        specs = specs[specs["spec_label"].isin(args.spec_labels)].copy()
        missing_labels = set(args.spec_labels) - set(specs["spec_label"])
        if missing_labels:
            raise ValueError(f"unknown selected specification labels: {sorted(missing_labels)}")
    required = {
        "rank",
        "spatial_alpha",
        "temporal_alpha",
        "train_days",
        "iterations",
        "recency_half_life_days",
    }
    missing = required - set(specs.columns)
    if missing:
        raise ValueError(f"selected-spec CSV is missing columns: {sorted(missing)}")
    specs = specs.drop_duplicates(list(required)).reset_index(drop=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_specs_path": str(args.selected_specs.resolve()),
        "selected_specs_mtime_ns": args.selected_specs.stat().st_mtime_ns,
        "holdout_target_start": args.target_start,
        "holdout_target_end": args.target_end,
        "seeds": [int(seed) for seed in args.seeds],
        "zone_level": int(args.zone_level),
        "specifications": specs.to_dict("records"),
        "selection_frozen_before_evaluation": True,
    }
    (args.output_dir / "evaluation_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    for index, spec in specs.iterrows():
        command = [
            sys.executable,
            str(BACKTEST_SCRIPT),
            "--output-dir",
            str(args.output_dir),
            "--target-start",
            args.target_start,
            "--target-end",
            args.target_end,
            "--zone-level",
            args.zone_level,
            "--ranks",
            str(int(spec["rank"])),
            "--spatial-alphas",
            str(float(spec["spatial_alpha"])),
            "--temporal-alphas",
            str(float(spec["temporal_alpha"])),
            "--train-days",
            str(int(spec["train_days"])),
            "--seeds",
            *args.seeds,
            "--iterations",
            str(int(spec["iterations"])),
            "--recency-half-life-days",
            str(float(spec["recency_half_life_days"])),
            "--checkpoint-every",
            str(args.checkpoint_every),
        ]
        if args.cache_path is not None:
            command.extend(["--cache-path", str(args.cache_path)])
        if args.include_calibrated_cp:
            command.append("--include-calibrated-cp")
        if index > 0:
            command.append("--no-include-baselines")
        print(f"Evaluating frozen spec {index + 1}/{len(specs)}: {spec.get('spec_label', '')}", flush=True)
        subprocess.run(command, cwd=REPO_DIR, check=True)
    audit["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    (args.output_dir / "evaluation_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
