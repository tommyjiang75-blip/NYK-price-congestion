#!/usr/bin/env python3
"""Freeze graph-calendar specifications using tuning outcomes only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


REPO_DIR = Path(__file__).resolve().parents[1]
SPATIAL_METRICS = ["mean_origin_wape", "mean_destination_wape", "mean_od_wape"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tuning-summary",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_graph_calendar_tuning_20zone"
        / "configuration_summary.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_graph_calendar_selection",
    )
    parser.add_argument("--required-folds", type=int, default=11)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tuning = pd.read_csv(args.tuning_summary)
    tuning = tuning[tuning["folds"].eq(args.required_folds)].copy()
    if tuning.empty:
        raise ValueError("no complete graph-calendar tuning configurations")
    unregularized = tuning[tuning["spatial_alpha"].eq(0)]
    if len(unregularized) != 1:
        raise ValueError("expected exactly one unregularized graph-calendar row")
    baseline = unregularized.iloc[0]
    primary = tuning.sort_values(
        ["mean_daily_wape", "mean_od_wape", "spatial_alpha"]
    ).iloc[0]
    nonzero = tuning[tuning["spatial_alpha"].gt(0)].copy()
    pareto = nonzero[nonzero["mean_daily_wape"].le(baseline["mean_daily_wape"])]
    for metric in SPATIAL_METRICS:
        pareto = pareto[pareto[metric].le(baseline[metric])]
    if pareto.empty:
        raise ValueError("no nonzero graph penalty Pareto-improves on the unregularized model")
    balanced = pareto.sort_values(
        ["mean_od_wape", "mean_daily_wape", "spatial_alpha"]
    ).iloc[0]
    rows = []
    for label, row, basis in (
        (
            "primary_daily_wape",
            primary,
            "lowest mean daily WAPE; OD WAPE and smaller alpha tie breakers",
        ),
        (
            "balanced_pareto",
            balanced,
            "nonzero alpha improving daily, origin, destination, and OD WAPE versus alpha=0; lowest OD WAPE",
        ),
        ("no_graph_ablation", baseline, "alpha=0 reference"),
    ):
        rows.append(
            {
                "spec_label": label,
                "model_spec": row["model_spec"],
                "spatial_alpha": float(row["spatial_alpha"]),
                "train_days": int(row["train_days"]),
                "tuning_mean_daily_wape": float(row["mean_daily_wape"]),
                "tuning_mean_origin_wape": float(row["mean_origin_wape"]),
                "tuning_mean_destination_wape": float(row["mean_destination_wape"]),
                "tuning_mean_od_wape": float(row["mean_od_wape"]),
                "selection_basis": basis,
            }
        )
    selected = pd.DataFrame(rows).drop_duplicates("model_spec", keep="first")
    selected.to_csv(output_dir / "selected_specs.csv", index=False)
    audit = {
        "selection_input": str(args.tuning_summary.resolve()),
        "required_folds": args.required_folds,
        "holdout_results_used": False,
        "primary_endpoint": "mean_daily_wape",
        "balanced_rule": "Pareto improvement over alpha=0 on daily, origin, destination, and OD WAPE",
        "selected": selected.to_dict("records"),
    }
    (output_dir / "selection_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(selected.to_string(index=False))


if __name__ == "__main__":
    main()
