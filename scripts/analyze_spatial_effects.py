#!/usr/bin/env python3
"""Validate monthly spatial counts before estimating policy-period effects.

Uses frozen forecasts only. Historical summaries use the eleven 2024 targets,
never February 2025. Effects are observed minus the no-policy counterfactual;
their causal interpretation requires the assumptions stated in the paper.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/audited_transit_coverage"
OUTPUT = ROOT / "outputs/audited_spatial_effects"
HISTORY = tuple(f"2024-{month:02}" for month in range(2, 13))
POLICY = "2025-02"
TARGETS = HISTORY + (POLICY,)
KEYS = ["model", "radius_m", "resolution", "unit"]
LOW_CLASSES = ("higher_to_lower", "lower_to_higher", "lower_to_lower")


def validate_counts(frame: pd.DataFrame) -> None:
    """Reject incomplete, duplicate, or invalid monthly counts."""
    if frame.duplicated(KEYS + ["target_month"]).any():
        raise ValueError("duplicate spatial unit and target")
    values = frame[["actual", "predicted"]].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("counts must be finite and nonnegative")
    for _, group in frame.groupby(KEYS):
        if set(group.target_month) != set(TARGETS):
            raise ValueError("each unit requires all historical and policy targets")


def summarize_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep historical monthly error and policy-period effect separate."""
    validate_counts(frame)
    rows = []
    for key, group in frame.groupby(KEYS, sort=True):
        past = group[group.target_month.isin(HISTORY)]
        current = group[group.target_month.eq(POLICY)].iloc[0]
        observed, predicted = past.actual.to_numpy(), past.predicted.to_numpy()
        historical_gap = observed - predicted
        denominator = observed.sum()
        monthly_percent = np.divide(
            100 * historical_gap, observed,
            out=np.full(len(past), np.nan), where=observed > 0,
        )
        defined = monthly_percent[np.isfinite(monthly_percent)]
        effect = float(current.actual - current.predicted)
        rows.append({
            **dict(zip(KEYS, key)),
            "historical_targets": len(past),
            "historical_observed_trips": float(denominator),
            "historical_monthly_count_wape_percent":
                100 * np.abs(historical_gap).sum() / denominator
                if denominator > 0 else np.nan,
            "historical_signed_gap_percent":
                100 * historical_gap.sum() / denominator
                if denominator > 0 else np.nan,
            "historical_monthly_gap_min_percent": defined.min() if len(defined) else np.nan,
            "historical_monthly_gap_max_percent": defined.max() if len(defined) else np.nan,
            "historical_positive_gap_months": int((historical_gap > 0).sum()),
            "policy_observed": float(current.actual),
            "policy_counterfactual": float(current.predicted),
            "policy_effect_trips": effect,
            "policy_effect_percent_observed":
                100 * effect / current.actual if current.actual > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def coverage_counts(folds: pd.DataFrame) -> pd.DataFrame:
    """Use disjoint all-trip classes and a declared lower-coverage subset."""
    rows = []
    selected = folds[folds.universe.eq("all_trips")]
    for (model, radius, target), group in selected.groupby(["model", "radius_m", "target_month"]):
        if len(group) != 5 or group.flow_class.nunique() != 5:
            raise ValueError("expected the five disjoint coverage classes")
        common = {"model": model, "radius_m": radius, "target_month": target}
        for row in group.itertuples():
            rows.append({**common, "resolution": "coverage_class", "unit": row.flow_class,
                         "actual": row.actual, "predicted": row.predicted})
        lower = group[group.flow_class.isin(LOW_CLASSES)]
        rows.append({**common, "resolution": "coverage_subset",
                     "unit": "any_lower_excluding_airport_other",
                     "actual": lower.actual.sum(), "predicted": lower.predicted.sum()})
    return pd.DataFrame(rows)


def od_counts(folds: pd.DataFrame) -> pd.DataFrame:
    """Aggregate each frozen monthly OD matrix without rescaling predictions."""
    expected = {(i, j) for i in range(1, 21) for j in range(1, 21)}
    rows = []
    for target, group in folds.groupby("target_month"):
        pairs = set(zip(group.origin_group, group.destination_group))
        if len(group) != 400 or pairs != expected:
            raise ValueError("expected exactly one complete 20 by 20 OD matrix")
        common = {"model": "balanced_ensemble", "radius_m": 0, "target_month": target}
        rows.append({**common, "resolution": "citywide", "unit": "all_trips",
                     "actual": group.actual.sum(), "predicted": group.predicted.sum()})
        for resolution, field in (("origin", "origin_group"), ("destination", "destination_group")):
            for group_id, margin in group.groupby(field):
                rows.append({**common, "resolution": resolution, "unit": str(group_id),
                             "actual": margin.actual.sum(), "predicted": margin.predicted.sum()})
        for row in group.itertuples():
            rows.append({**common, "resolution": "od", "unit": f"{row.origin_group}:{row.destination_group}",
                         "actual": row.actual, "predicted": row.predicted})
    return pd.DataFrame(rows)


def rolling_calibration(folds: pd.DataFrame, minimum_history: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scale each disjoint class using only complete targets before its cutoff.

    The minimum of five available targets is fixed for this supplementary
    check. August through December 2024 are evaluated; February 2025 uses
    all eleven prior targets. Never use a partly observed target month.
    """
    if minimum_history < 1:
        raise ValueError("minimum_history must be positive")
    validate_counts(folds)
    selected = folds[folds.resolution.eq("coverage_class")]
    rows = []
    for key, group in selected.groupby(KEYS):
        group = group.copy()
        group["end_exclusive"] = pd.to_datetime(group.target_month + "-01") + pd.Timedelta(days=28)
        for target in TARGETS:
            cutoff = pd.Timestamp(target + "-01") - pd.Timedelta(days=27)
            history = group[group.target_month.isin(HISTORY) & (group.end_exclusive <= cutoff)]
            if len(history) < minimum_history:
                continue
            current = group[group.target_month.eq(target)].iloc[0]
            denominator = history.predicted.sum()
            if denominator <= 0:
                raise ValueError("calibration requires positive prior predicted volume")
            scale = float(history.actual.sum() / denominator)
            rows.append({
                **dict(zip(KEYS, key)), "target_month": target,
                "cutoff": cutoff.date().isoformat(),
                "calibration_months": len(history),
                "last_calibration_end_exclusive": history.end_exclusive.max().date().isoformat(),
                "scale": scale, "actual": float(current.actual),
                "predicted": float(current.predicted),
                "calibrated_predicted": float(current.predicted * scale),
            })
    detail = pd.DataFrame(rows)
    if detail.empty:
        raise ValueError("no targets have enough prior history")
    # Classes partition all trips. These aggregate rows are not independent.
    aggregate_rows = []
    for key, group in detail.groupby(["model", "radius_m", "target_month"]):
        for name, subset in (
            ("all_trips", group),
            ("any_lower_excluding_airport_other", group[group.unit.isin(LOW_CLASSES)]),
        ):
            aggregate_rows.append({
                **dict(zip(["model", "radius_m", "target_month"], key)),
                "resolution": "calibration_aggregate", "unit": name,
                "cutoff": group.cutoff.iloc[0],
                "calibration_months": group.calibration_months.iloc[0],
                "last_calibration_end_exclusive": group.last_calibration_end_exclusive.iloc[0],
                "scale": np.nan,
                **{col: subset[col].sum()
                   for col in ("actual", "predicted", "calibrated_predicted")},
            })
    detail = pd.concat([detail, pd.DataFrame(aggregate_rows)], ignore_index=True)
    summaries = []
    for key, group in detail.groupby(KEYS):
        past = group[group.target_month.ne(POLICY)]
        current = group[group.target_month.eq(POLICY)].iloc[0]
        denominator = past.actual.sum()
        summaries.append({
            **dict(zip(KEYS, key)), "validation_targets": len(past),
            "first_validation_target": past.target_month.min(),
            "last_validation_target": past.target_month.max(),
            "base_monthly_count_wape_percent":
                100 * (past.actual - past.predicted).abs().sum() / denominator,
            "calibrated_monthly_count_wape_percent":
                100 * (past.actual - past.calibrated_predicted).abs().sum() / denominator,
            "policy_observed": current.actual,
            "policy_base_counterfactual": current.predicted,
            "policy_calibrated_counterfactual": current.calibrated_predicted,
            "policy_base_effect_trips": current.actual - current.predicted,
            "policy_calibrated_effect_trips": current.actual - current.calibrated_predicted,
        })
    return detail, pd.DataFrame(summaries)


def main() -> None:
    paths = [SOURCE / name for name in (
        "fold_share_gaps.csv", "od_share_gaps.csv", "group_coverage.csv",
    )]
    source_folds = pd.read_csv(paths[0])
    dates = source_folds[["target_month", "cutoff"]].drop_duplicates()
    gaps = pd.to_datetime(dates.target_month + "-01") - pd.to_datetime(dates.cutoff)
    if not gaps.dt.days.eq(27).all() or not source_folds.uses_target_outcomes_for_training.eq(False).all():
        raise ValueError("source forecast cutoff audit failed")
    counts = pd.concat([
        coverage_counts(source_folds), od_counts(pd.read_csv(paths[1])),
    ], ignore_index=True)
    summary = summarize_counts(counts)
    for target in TARGETS:
        month = counts[counts.target_month.eq(target)]
        city = month[month.resolution.eq("citywide")].iloc[0]
        for resolution in ("origin", "destination", "od"):
            totals = month[month.resolution.eq(resolution)][["actual", "predicted"]].sum()
            np.testing.assert_allclose(totals, [city.actual, city.predicted], rtol=1e-12, atol=1e-7)
        for radius in (400, 800, 1200):
            coverage = month[(month.model == "balanced_ensemble")
                             & (month.radius_m == radius) & (month.resolution == "coverage_class")]
            np.testing.assert_allclose(
                coverage[["actual", "predicted"]].sum(),
                [city.actual, city.predicted], rtol=1e-12, atol=1e-7,
            )
    geography = pd.read_csv(paths[2])
    names = geography.drop_duplicates("group_id").set_index("group_id").group_name.to_dict()
    margins = summary[summary.resolution.isin(["origin", "destination"])].copy()
    margins["group_id"] = margins.unit.astype(int)
    margins["group_name"] = margins.group_id.map(names)
    cells = summary[summary.resolution.eq("od")].copy()
    cells[["origin_group", "destination_group"]] = cells.unit.str.split(":", expand=True).astype(int)
    cells["origin_name"] = cells.origin_group.map(names)
    cells["destination_name"] = cells.destination_group.map(names)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts.to_csv(OUTPUT / "monthly_counts.csv", index=False)
    summary.to_csv(OUTPUT / "validation_and_effects.csv", index=False)
    margins.to_csv(OUTPUT / "group_effects.csv", index=False)
    cells.to_csv(OUTPUT / "od_effects.csv", index=False)
    summary[summary.resolution.str.startswith("coverage")].to_csv(
        OUTPUT / "coverage_count_validation.csv", index=False)
    calibrated_folds, calibration_summary = rolling_calibration(counts)
    calibrated_folds.to_csv(OUTPUT / "rolling_calibration_folds.csv", index=False)
    calibration_summary.to_csv(OUTPUT / "rolling_calibration_summary.csv", index=False)
    audit = {
        "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in paths},
        "historical_targets": HISTORY, "policy_target": POLICY,
        "historical_metrics_exclude_policy": True,
        "frozen_forecasts_only": True, "hyperparameters_retuned": False,
        "post_benchmark_supplementary_analysis": True,
        "spatial_units": len(summary), "monthly_records": len(counts),
        "count_mass_checks_passed": True,
        "wape_definition": "sum over historical months of absolute monthly count error / sum observed",
        "signed_gap_definition": "observed minus predicted; positive means underprediction",
        "policy_effect_definition": "observed minus no-policy counterfactual",
        "causal_interpretation": "conditional on the manuscript counterfactual assumptions",
        "zero_observed_denominators": "undefined percentages remain missing, counts are retained",
        "coverage_geography": "fixed August 2024 geography, not historical service reconstruction",
        "supplementary_calibration": {
            "minimum_complete_prior_targets": 5,
            "rule": "per disjoint coverage class, sum prior actual / sum prior predicted",
            "availability": "historical target end_exclusive <= prediction cutoff",
            "validation_targets": [f"2024-{m:02}" for m in range(8, 13)],
            "policy_calibration_targets": HISTORY,
            "primary_forecast_replaced": False,
            "rule_selected_by_validation_or_policy_score": False,
        },
    }
    (OUTPUT / "run_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Wrote {len(summary)} spatial summaries from {len(counts)} frozen monthly records.")


if __name__ == "__main__":
    main()
