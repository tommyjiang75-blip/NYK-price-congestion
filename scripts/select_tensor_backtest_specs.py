#!/usr/bin/env python3
"""Freeze tensor specifications using tuning folds only.

The primary endpoint is mean daily WAPE.  Total percentage error and OD WAPE
are deterministic tie breakers.  The selected CSV is intended to be created
before any holdout-fold result is inspected.
"""

from __future__ import annotations

import argparse
import json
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
        / "audited_rolling_tuning_20zone_complete"
        / "configuration_summary.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_rolling_model_selection",
    )
    parser.add_argument("--required-folds", type=int, default=11)
    return parser.parse_args()


def sort_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(
        [
            "mean_daily_wape",
            "mean_absolute_total_percent_error",
            "mean_od_wape",
            "rank",
            "train_days",
        ]
    ).reset_index(drop=True)


def spec_row(label: str, row: pd.Series, basis: str) -> dict:
    return {
        "spec_label": label,
        "rank": int(row["rank"]),
        "spatial_alpha": float(row["spatial_alpha"]),
        "temporal_alpha": float(row["temporal_alpha"]),
        "train_days": int(row["train_days"]),
        "iterations": int(row["iterations"]),
        "recency_half_life_days": float(row["recency_half_life_days"]),
        "tuning_mean_daily_wape": float(row["mean_daily_wape"]),
        "tuning_mean_absolute_total_percent_error": float(
            row["mean_absolute_total_percent_error"]
        ),
        "tuning_mean_od_wape": float(row["mean_od_wape"]),
        "selection_basis": basis,
    }


def matched_row(
    label: str,
    primary: pd.Series,
    spatial_alpha: float,
    temporal_alpha: float,
    candidates: pd.DataFrame,
) -> dict:
    matched = candidates[
        candidates["rank"].eq(primary["rank"])
        & candidates["train_days"].eq(primary["train_days"])
        & candidates["spatial_alpha"].eq(spatial_alpha)
        & candidates["temporal_alpha"].eq(temporal_alpha)
    ]
    if matched.empty:
        raise ValueError(f"tuning grid does not contain matched ablation: {label}")
    row = matched.iloc[0]
    return spec_row(label, row, "matched ablation at the frozen rank and training window")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(args.tuning_summary)
    candidates = summary[
        summary["model_family"].eq("graph_cp")
        & summary["folds"].eq(args.required_folds)
    ].copy()
    if candidates.empty:
        raise ValueError(
            f"no tensor configuration has exactly {args.required_folds} completed tuning folds"
        )
    candidates = sort_candidates(candidates)
    primary = candidates.iloc[0]
    unregularized = sort_candidates(
        candidates[candidates["spatial_alpha"].eq(0) & candidates["temporal_alpha"].eq(0)]
    ).iloc[0]
    regularized = candidates[
        candidates["spatial_alpha"].gt(0) & candidates["temporal_alpha"].gt(0)
    ]
    best_regularized = sort_candidates(regularized).iloc[0] if not regularized.empty else None

    rows = [
        spec_row(
            "primary_tuning_winner",
            primary,
            "lowest mean daily WAPE on tuning folds; total-error and OD-WAPE tie breakers",
        ),
        spec_row(
            "best_unregularized",
            unregularized,
            "lowest mean daily WAPE among alpha_s=alpha_t=0 tuning configurations",
        ),
        matched_row(
            "matched_no_regularization", primary, 0.0, 0.0, candidates
        ),
        matched_row(
            "matched_spatial_only",
            primary,
            float(primary["spatial_alpha"]),
            0.0,
            candidates,
        ),
        matched_row(
            "matched_temporal_only",
            primary,
            0.0,
            float(primary["temporal_alpha"]),
            candidates,
        ),
        matched_row(
            "matched_space_time",
            primary,
            float(primary["spatial_alpha"]),
            float(primary["temporal_alpha"]),
            candidates,
        ),
    ]
    if best_regularized is not None:
        rows.append(
            spec_row(
                "best_strictly_regularized",
                best_regularized,
                "lowest mean daily WAPE with both regularization weights positive",
            )
        )
    selected = pd.DataFrame(rows).drop_duplicates(
        ["rank", "spatial_alpha", "temporal_alpha", "train_days", "iterations"],
        keep="first",
    )
    selected.to_csv(output_dir / "selected_specs.csv", index=False)
    candidates.head(50).to_csv(output_dir / "top_50_tuning_specs.csv", index=False)
    audit = {
        "selection_data": str(args.tuning_summary),
        "required_tuning_folds": args.required_folds,
        "primary_endpoint": "mean_daily_wape",
        "tie_breakers": ["mean_absolute_total_percent_error", "mean_od_wape"],
        "holdout_results_used": False,
        "primary_spec": selected.iloc[0].to_dict(),
        "selected_specifications": len(selected),
    }
    (output_dir / "selection_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(selected.to_string(index=False))


if __name__ == "__main__":
    main()
