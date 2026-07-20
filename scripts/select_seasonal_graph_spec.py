#!/usr/bin/env python3
"""Freeze seasonal--graph ensemble specifications using tuning folds only."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


REPO_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tuning-summary",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_seasonal_graph_tuning_20zone"
        / "configuration_summary.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_seasonal_graph_selection",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tuning = pd.read_csv(args.tuning_summary)
    if set(tuning["folds"]) != {11}:
        raise ValueError("selection requires eleven complete tuning folds per model")
    primary = tuning.sort_values(
        ["mean_daily_wape", "mean_od_wape", "seasonal_weight"],
        ascending=[True, True, False],
    ).iloc[0]
    tuning = tuning.copy()
    tuning["multiscale_mean_wape"] = tuning[
        ["mean_daily_wape", "mean_origin_wape", "mean_destination_wape", "mean_od_wape"]
    ].mean(axis=1)
    balanced = tuning.sort_values(
        ["multiscale_mean_wape", "mean_daily_wape", "seasonal_weight"],
        ascending=[True, True, False],
    ).iloc[0]
    pure_seasonal = tuning[tuning["seasonal_weight"].eq(1.0)].iloc[0]
    graph_only = tuning[
        tuning["seasonal_weight"].eq(0.0)
        & tuning["spatial_alpha"].eq(primary["spatial_alpha"])
    ].iloc[0]
    balanced_graph_only = tuning[
        tuning["seasonal_weight"].eq(0.0)
        & tuning["spatial_alpha"].eq(balanced["spatial_alpha"])
    ].iloc[0]
    selections = []
    for label, row, basis in (
        (
            "primary_tuning_winner",
            primary,
            "lowest 2023 mean daily WAPE; OD WAPE and larger seasonal weight tie breakers",
        ),
        (
            "balanced_multiscale",
            balanced,
            "lowest equal-weight mean of daily, origin, destination, and OD WAPE on 2023 tuning folds",
        ),
        ("pure_seasonal_ablation", pure_seasonal, "seasonal weight one reference"),
        (
            "graph_only_ablation",
            graph_only,
            "seasonal weight zero at the primary graph penalty",
        ),
        (
            "balanced_graph_only_ablation",
            balanced_graph_only,
            "seasonal weight zero at the balanced graph penalty",
        ),
    ):
        selections.append(
            {
                "spec_label": label,
                "model_spec": row["model_spec"],
                "spatial_alpha": row["spatial_alpha"],
                "seasonal_weight": row["seasonal_weight"],
                "graph_weight": row["graph_weight"],
                "train_days": int(row["train_days"]),
                "tuning_mean_daily_wape": row["mean_daily_wape"],
                "tuning_mean_origin_wape": row["mean_origin_wape"],
                "tuning_mean_destination_wape": row["mean_destination_wape"],
                "tuning_mean_od_wape": row["mean_od_wape"],
                "selection_basis": basis,
            }
        )
    selected = pd.DataFrame(selections).drop_duplicates("model_spec")
    selected.to_csv(output_dir / "selected_specs.csv", index=False)
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tuning_summary": str(args.tuning_summary.resolve()),
        "holdout_results_used": False,
        "selection_period": "2023-02 through 2023-12",
        "selected_models": selected["model_spec"].tolist(),
    }
    (output_dir / "selection_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(selected.to_string(index=False))


if __name__ == "__main__":
    main()
