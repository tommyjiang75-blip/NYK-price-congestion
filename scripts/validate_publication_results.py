#!/usr/bin/env python3
"""Validate completeness, leakage invariants, and paper-result consistency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_TARGETS = [f"2024-{month:02d}" for month in range(2, 13)]
METRICS = [
    "actual_total",
    "predicted_total",
    "total_percent_error",
    "daily_wape",
    "origin_wape",
    "destination_wape",
    "od_wape",
    "poisson_deviance_per_trip",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--require-265", action="store_true")
    return parser.parse_args()


def cp_name(row: pd.Series) -> str:
    return (
        f"cp_r{int(row['rank'])}_s{float(row['spatial_alpha']):g}"
        f"_t{float(row['temporal_alpha']):g}_w{int(row['train_days'])}"
    )


def main() -> None:
    args = parse_args()
    repo = args.repo_root.expanduser().resolve()
    outputs = repo / "outputs"
    checks: list[dict[str, object]] = []

    def record(name: str, value: object, passed: bool) -> None:
        checks.append({"check": name, "value": value, "passed": bool(passed)})

    def load_results(relative: str) -> pd.DataFrame:
        path = outputs / relative / "fold_results.csv"
        frame = pd.read_csv(path)
        record(f"{relative}: nonempty", len(frame), len(frame) > 0)
        leakage = frame["uses_target_outcomes_for_training"].astype(str).str.lower()
        record(f"{relative}: no target leakage flags", int(leakage.eq("true").sum()), not leakage.eq("true").any())
        finite = np.isfinite(frame[METRICS].to_numpy(np.float64)).all()
        record(f"{relative}: finite metrics", finite, finite)
        nonnegative = bool((frame[["actual_total", "predicted_total"]] >= 0).all().all())
        record(f"{relative}: nonnegative totals", nonnegative, nonnegative)
        dates = frame[[
            "cutoff",
            "training_start",
            "training_end_exclusive",
            "target_start",
            "target_end_exclusive",
        ]].apply(lambda column: pd.to_datetime(column, format="mixed"))
        gap = (dates["target_start"] - dates["cutoff"]).dt.days
        horizon = (dates["target_end_exclusive"] - dates["target_start"]).dt.days
        training_ends = dates["training_end_exclusive"].eq(dates["cutoff"])
        geometry = bool(gap.eq(27).all() and horizon.eq(28).all() and training_ends.all())
        record(f"{relative}: policy-matched geometry", geometry, geometry)
        targets = sorted(frame["target_month"].unique().tolist())
        record(f"{relative}: exact holdout targets", targets, targets == EXPECTED_TARGETS)
        return frame

    selected = pd.read_csv(
        outputs / "audited_rolling_model_selection" / "selected_specs.csv"
    )
    cp_specs = selected.apply(cp_name, axis=1).tolist()
    main_eval = load_results("audited_rolling_evaluation_20zone")
    for spec in cp_specs:
        for variant in (spec, f"hiercal365_{spec}"):
            rows = main_eval[main_eval["model_spec"].eq(variant)]
            complete = len(rows) == 55 and rows["target_month"].nunique() == 11 and rows["seed"].nunique() == 5
            record(f"20-zone {variant}: 11 folds x 5 seeds", len(rows), complete)

    share_eval = load_results("audited_share_tensor_evaluation_20zone")
    for spec in cp_specs:
        variant = f"sharecal365_{spec}"
        rows = share_eval[share_eval["model_spec"].eq(variant)]
        complete = len(rows) == 55 and rows["target_month"].nunique() == 11 and rows["seed"].nunique() == 5
        record(f"share {variant}: 11 folds x 5 seeds", len(rows), complete)

    deterministic_specs = [
        (
            "audited_graph_calendar_evaluation_20zone",
            "audited_graph_calendar_selection",
        ),
        (
            "audited_weather_graph_calendar_evaluation_20zone",
            "audited_weather_graph_calendar_selection",
        ),
        (
            "audited_seasonal_graph_evaluation_20zone",
            "audited_seasonal_graph_selection",
        ),
    ]
    deterministic_frames = {}
    for result_dir, selection_dir in deterministic_specs:
        frame = load_results(result_dir)
        deterministic_frames[result_dir] = frame
        frozen = pd.read_csv(outputs / selection_dir / "selected_specs.csv")
        for spec in frozen["model_spec"].unique():
            rows = frame[frame["model_spec"].eq(spec)]
            complete = len(rows) == 11 and rows["target_month"].nunique() == 11
            record(f"{result_dir} {spec}: 11 folds", len(rows), complete)
        audit = json.loads(
            (outputs / selection_dir / "selection_audit.json").read_text(
                encoding="utf-8"
            )
        )
        holdout_used = bool(audit.get("holdout_results_used", False))
        record(f"{selection_dir}: holdout unused", holdout_used, not holdout_used)

    graph = deterministic_frames["audited_graph_calendar_evaluation_20zone"]
    alpha_zero = graph[graph["model_spec"].eq("graph_calendar_s0_w365")].sort_values(
        "target_month"
    )
    calendar = main_eval[main_eval["model_spec"].eq("calendar_ridge_w365")]
    calendar = calendar.groupby("target_month", as_index=False)[METRICS].mean().sort_values(
        "target_month"
    )
    graph_zero_matches = np.allclose(
        alpha_zero[METRICS].to_numpy(np.float64),
        calendar[METRICS].to_numpy(np.float64),
        rtol=1e-9,
        atol=1e-8,
    )
    record("graph alpha zero matches calendar ridge", graph_zero_matches, graph_zero_matches)

    tuning = pd.read_csv(
        outputs / "audited_rolling_tuning_20zone_complete" / "fold_results.csv"
    )
    cp_tuning = tuning[tuning["model_family"].eq("graph_cp")]
    tuning_complete = len(cp_tuning) == 4400 and cp_tuning["target_month"].nunique() == 11
    record("CP tuning has 4,400 frozen-search fits", len(cp_tuning), tuning_complete)

    paper_audit = json.loads(
        (
            outputs
            / "audited_rolling_paper_results"
            / "paper_results_audit.json"
        ).read_text(encoding="utf-8")
    )
    bound = bool(paper_audit.get("seasonal_graph_convex_loss_bound_verified"))
    record("seasonal--graph convex loss bound verified", bound, bound)

    policy = pd.read_csv(
        outputs
        / "audited_selected_policy_tensor"
        / "policy_counterfactual_comparison.csv"
    )
    principal = policy[
        policy["model_spec"].isin(
            [
                "seasonal_yoy_w365",
                "seasonal_graph_s1_q0.1_w365",
                "seasonal_graph_s0.1_q0.3_w365",
                "graph_calendar_s1_w365",
                "cp_r12_s0.1_t1_w365",
            ]
        )
    ]
    totals_agree = principal["actual_total"].nunique() == 1 and np.isclose(
        principal["actual_total"].iloc[0], 3_577_512.0
    )
    record("policy observed totals agree", principal["actual_total"].unique().tolist(), totals_agree)
    intervals_cover = bool(principal["observed_inside_empirical_interval"].all())
    record("principal policy intervals cover observed", intervals_cover, intervals_cover)

    mechanism_dir = outputs / "audited_policy_mechanisms"
    mechanism_audit = json.loads(
        (mechanism_dir / "run_audit.json").read_text(encoding="utf-8")
    )
    record(
        "mechanism counts match daily OD cache",
        mechanism_audit.get("cache_totals_match_daily_od"),
        mechanism_audit.get("cache_totals_match_daily_od") is True,
    )
    record(
        "mechanism February total agrees",
        mechanism_audit.get("february_2025_valid_rows"),
        mechanism_audit.get("february_2025_valid_rows") == 3_577_512,
    )
    mechanism_summary = pd.read_csv(mechanism_dir / "mechanism_summary.csv")
    record(
        "mechanism diagnostics use eleven historical origins",
        mechanism_summary["historical_origins"].unique().tolist(),
        bool(mechanism_summary["historical_origins"].eq(11).all()),
    )
    expected_mechanism_values = {
        "endpoint_touches_minus_outside_gap_pp": -4.079031843885717,
        "short_minus_long_gap_pp:all": -10.043022145632635,
        "minutes_per_mile_gap_percent": -7.8408978809640875,
    }
    observed_mechanism_values = mechanism_summary.set_index("diagnostic")[
        "policy_value"
    ]
    mechanism_values_match = all(
        name in observed_mechanism_values
        and np.isclose(observed_mechanism_values.loc[name], value, atol=1e-9)
        for name, value in expected_mechanism_values.items()
    )
    record(
        "mechanism summary matches paper values",
        observed_mechanism_values.to_dict(),
        mechanism_values_match,
    )

    clipping = pd.read_csv(outputs / "audited_graph_clipping/fold_diagnostics.csv")
    expected_clipping_pairs = {
        (target, alpha)
        for target in EXPECTED_TARGETS + ["2025-02"]
        for alpha in (0.0, 0.1, 1.0)
    }
    clipping_pairs = set(
        clipping[["target_month", "spatial_alpha"]].itertuples(index=False, name=None)
    )
    record(
        "graph clipping: 36 frozen specification fits",
        len(clipping),
        len(clipping) == 36 and clipping_pairs == expected_clipping_pairs,
    )
    invariant_error = clipping["raw_total_invariance_max_abs_error"]
    record(
        "graph clipping: raw daily totals invariant",
        float(invariant_error.max()),
        bool(np.isfinite(invariant_error).all() and invariant_error.le(1e-5).all()),
    )
    identity = np.allclose(
        clipping["predicted_total"],
        clipping["raw_prediction_total"] + clipping["clipping_added_trips"],
        rtol=1e-12, atol=1e-6,
    )
    record("graph clipping: nonnegative mass identity", identity, identity)
    expected_clipped = pd.concat([
        graph[["target_month", "model_spec", "predicted_total"]],
        policy.assign(target_month="2025-02")[[
            "target_month", "model_spec", "predicted_total"
        ]],
    ], ignore_index=True)
    matched = clipping.merge(
        expected_clipped, on=["target_month", "model_spec"],
        suffixes=("", "_frozen"), validate="one_to_one",
    )
    frozen_match = len(matched) == 36 and np.allclose(
        matched["predicted_total"], matched["predicted_total_frozen"],
        rtol=1e-10, atol=1e-5,
    )
    record("graph clipping: matches frozen forecasts", frozen_match, frozen_match)
    clipping_summary = clipping[clipping["target_month"].ne("2025-02")].groupby(
        "spatial_alpha"
    )[["raw_negative_prediction_fraction", "clipping_percent_of_prediction"]].mean()
    summary_matches = np.allclose(
        clipping_summary.loc[[0.0, 0.1, 1.0]].to_numpy(),
        [[0.04502435064935065, 0.06911422318629815],
         [0.1573538961038961, 0.16408621839112125],
         [0.5909172077922078, 2.994550860313582]],
        rtol=1e-9, atol=1e-9,
    )
    record(
        "graph clipping: summary matches reported results",
        clipping_summary.to_dict(), summary_matches,
    )

    structure_dir = outputs / "audited_forecast_structure"
    structure = pd.read_csv(structure_dir / "fold_error_components.csv")
    expected_structure_specs = {
        "seasonal_yoy_w365", "weekday_mean_w365", "graph_calendar_s0_w365",
        "graph_calendar_s0.1_w365", "graph_calendar_s1_w365",
        "seasonal_graph_s1_q0.1_w365", "seasonal_graph_s0.1_q0.3_w365",
        "diagnostic_seasonal_calendar_q0.3",
    }
    expected_structure_pairs = {
        (target, spec)
        for target in EXPECTED_TARGETS + ["2025-02"]
        for spec in expected_structure_specs
    }
    observed_structure_pairs = set(
        structure[["target_month", "model_spec"]].itertuples(index=False, name=None)
    )
    record(
        "forecast structure: twelve targets and eight fixed specifications",
        len(structure),
        len(structure) == 96 and observed_structure_pairs == expected_structure_pairs,
    )
    component_columns = [
        "conditional_od_wape_percent", "volume_deviance_per_trip",
        "allocation_deviance_per_trip", "total_deviance_per_trip",
    ]
    components_finite = np.isfinite(structure[component_columns].to_numpy()).all()
    decomposition_ok = bool(
        components_finite
        and structure[component_columns].ge(-1e-9).all().all()
        and structure["decomposition_absolute_error"].le(1e-6).all()
    )
    record("forecast structure: finite exact deviance decomposition", decomposition_ok, decomposition_ok)
    structure_summary = pd.read_csv(structure_dir / "historical_error_components.csv").set_index("model_spec")
    conditional_table = {
        "seasonal_yoy_w365": 10.19, "graph_calendar_s0_w365": 8.84,
        "graph_calendar_s1_w365": 11.84, "seasonal_graph_s0.1_q0.3_w365": 8.22,
        "diagnostic_seasonal_calendar_q0.3": 8.12,
    }
    conditional_matches = all(
        round(float(structure_summary.loc[name, "conditional_od_wape_percent"]), 2) == value
        for name, value in conditional_table.items()
    )
    record("forecast structure: conditional OD table agrees", conditional_table, conditional_matches)
    composition = pd.read_csv(structure_dir / "composition_summary.csv").set_index("contrast")
    composition_values_match = bool(
        set(composition.index) == {"short_relative_to_long", "crz_endpoint_relative_to_outside"}
        and composition["historical_months"].eq(11).all()
        and np.isclose(composition.loc["short_relative_to_long", "policy_ratio"], 0.8984786143680449, rtol=1e-9, atol=1e-9)
        and np.isclose(composition.loc["crz_endpoint_relative_to_outside", "policy_ratio"], 0.9530493081392283, rtol=1e-9, atol=1e-9)
    )
    record("forecast structure: composition ratios agree", composition["policy_ratio"].to_dict(), composition_values_match)
    structure_audit = json.loads((structure_dir / "run_audit.json").read_text())
    diagnostic_flags = bool(
        structure_audit.get("hyperparameters_retuned") is False
        and structure_audit.get("conditional_metric_is_not_an_ex_ante_forecast") is True
        and structure_audit.get("non_graph_ensemble_is_post_benchmark_control") is True
    )
    record("forecast structure: diagnostic interpretation documented", diagnostic_flags, diagnostic_flags)

    transit_dir = outputs / "audited_transit_coverage"
    transit = pd.read_csv(transit_dir / "fold_share_gaps.csv")
    transit_summary = pd.read_csv(transit_dir / "policy_summary.csv")
    coverage = pd.read_csv(transit_dir / "group_coverage.csv")
    keys = ["target_month", "model", "radius_m", "universe"]
    expected_sizes = transit.groupby(keys).size()
    expected = np.where(expected_sizes.index.get_level_values("universe") == "all_trips", 5, 4)
    complete = (len(transit) == 972 and len(expected_sizes) == 216
                and np.array_equal(expected_sizes.to_numpy(), expected)
                and sorted(transit.target_month.unique()) == EXPECTED_TARGETS + ["2025-02"]
                and transit.model.nunique() == 3 and set(transit.radius_m) == {400, 800, 1200}
                and not transit.duplicated(keys + ["flow_class"]).any())
    record("transit coverage: all targets, models, radii and flow classes", len(transit), complete)
    sums = transit.groupby(keys)[["actual_share_percent", "predicted_share_percent", "share_gap_pp"]].sum()
    shares_ok = (np.allclose(sums.iloc[:, :2], 100, atol=1e-9)
                 and np.allclose(sums.share_gap_pp, 0, atol=1e-9)
                 and np.isfinite(transit.select_dtypes("number")).all().all())
    record("transit coverage: complete shares conserve mass", bool(shares_ok), bool(shares_ok))
    primary = transit_summary[(transit_summary.model == "balanced_ensemble")
                              & (transit_summary.radius_m == 800)
                              & (transit_summary.universe == "non_airport_other")]
    higher = primary.set_index("flow_class").loc["higher_to_higher"]
    paper_values = [
        round(100 - higher.actual_share_percent, 2),
        round(100 - higher.predicted_share_percent, 2),
        round(-higher.share_gap_pp, 2),
    ]
    record("transit coverage: reported lower-coverage endpoint shares", paper_values,
           paper_values == [2.16, 1.33, 0.84])
    sensitivity = transit_summary[(transit_summary.universe == "non_airport_other")
                                   & (transit_summary.flow_class == "higher_to_higher")]
    exceeds_history = (len(sensitivity) == 9
                       and (sensitivity.share_gap_pp < sensitivity.historical_min_pp).all())
    record("transit coverage: reported comparison across all nine specifications",
           len(sensitivity), bool(exceeds_history))
    coverage_ok = (len(coverage) == 60 and coverage.groupby("radius_m").size().eq(20).all()
                   and coverage.covered_area_fraction.between(0, 1).all())
    record("transit coverage: fixed geometry covers all model groups", len(coverage), bool(coverage_ok))
    transit_audit = json.loads((transit_dir / "run_audit.json").read_text())
    flags_ok = (transit_audit["forecast_hyperparameters_retuned"] is False
                and transit_audit["all_frozen_balanced_model_metrics_match"] is True
                and transit_audit["group_thresholds_not_selected_on_outcomes"] is True
                and transit_audit["geography"]["locations_without_geometry"] == [264, 265]
                and transit["uses_target_outcomes_for_training"].eq(False).all())
    record("transit coverage: fixed forecasts and declared spatial scope", flags_ok, flags_ok)

    spatial_dir = outputs / "audited_spatial_effects"
    spatial = pd.read_csv(spatial_dir / "validation_and_effects.csv")
    spatial_months = pd.read_csv(spatial_dir / "monthly_counts.csv")
    spatial_keys = ["model", "radius_m", "resolution", "unit"]
    complete_spatial = (
        len(spatial) == 495 and len(spatial_months) == 5940
        and spatial.historical_targets.eq(11).all()
        and not spatial.duplicated(spatial_keys).any()
        and spatial_months.groupby(spatial_keys).size().eq(12).all()
    )
    record("spatial effects: complete frozen monthly spatial units",
           len(spatial), bool(complete_spatial))
    past = spatial_months[spatial_months.target_month.isin(EXPECTED_TARGETS)].copy()
    past["absolute_error"] = (past.actual - past.predicted).abs()
    historical = past.groupby(spatial_keys)[["actual", "absolute_error"]].sum()
    recomputed = (100 * historical.absolute_error
                  / historical.actual.replace(0, np.nan)).rename("recomputed")
    checked = spatial.set_index(spatial_keys).join(recomputed)
    record("spatial effects: validation WAPE excludes policy outcomes", True,
           bool(np.allclose(checked.historical_monthly_count_wape_percent,
                            checked.recomputed, equal_nan=True)))
    class_counts = spatial[(spatial.model == "balanced_ensemble")
                           & (spatial.radius_m == 800)
                           & (spatial.resolution == "coverage_class")].set_index("unit")
    expected_counts = {
        "higher_to_higher": (3225209, 2725054, 500155),
        "higher_to_lower": (28592, 18864, 9728),
        "lower_to_higher": (21883, 9417, 12466),
        "lower_to_lower": (20771, 8315, 12456),
        "airport_or_other_endpoint": (281057, 305805, -24748),
    }
    count_table_matches = all(
        tuple(round(class_counts.loc[name, field]) for field in (
            "policy_observed", "policy_counterfactual", "policy_effect_trips")) == values
        for name, values in expected_counts.items()
    )
    record("spatial effects: manuscript count-effect table agrees",
           expected_counts, count_table_matches)
    city_effect = spatial.loc[spatial.resolution.eq("citywide"), "policy_effect_trips"].iloc[0]
    conservation = np.isclose(class_counts.policy_effect_trips.sum(), city_effect)
    for resolution in ("origin", "destination", "od"):
        conservation = conservation and np.isclose(
            spatial.loc[spatial.resolution.eq(resolution), "policy_effect_trips"].sum(),
            city_effect)
    record("spatial effects: count effects conserve citywide total",
           float(city_effect), bool(conservation))
    calibrated = pd.read_csv(spatial_dir / "rolling_calibration_folds.csv")
    calibrated_summary = pd.read_csv(spatial_dir / "rolling_calibration_summary.csv")
    available = (
        pd.to_datetime(calibrated.last_calibration_end_exclusive)
        <= pd.to_datetime(calibrated.cutoff)
    ).all()
    calibration_design_ok = (
        len(calibrated_summary) == 63 and len(calibrated) == 378
        and available and calibrated_summary.validation_targets.eq(5).all()
        and set(calibrated.target_month) == {
            "2024-08", "2024-09", "2024-10", "2024-11", "2024-12", "2025-02"}
        and calibrated.loc[calibrated.target_month.eq("2025-02"), "calibration_months"].eq(11).all()
    )
    record("spatial effects: rolling calibration respects cutoff and validation split",
           len(calibrated), bool(calibration_design_ok))
    lower = calibrated_summary[
        calibrated_summary.model.eq("balanced_ensemble")
        & calibrated_summary.radius_m.eq(800)
        & calibrated_summary.unit.eq("any_lower_excluding_airport_other")].iloc[0]
    calibrated_values = [
        round(lower.base_monthly_count_wape_percent, 2),
        round(lower.calibrated_monthly_count_wape_percent, 2),
        round(lower.policy_calibrated_effect_trips),
    ]
    record("spatial effects: reported supplementary calibration agrees",
           calibrated_values, calibrated_values == [23.10, 15.15, 22826])
    spatial_audit = json.loads((spatial_dir / "run_audit.json").read_text())
    spatial_flags = (
        spatial_audit["hyperparameters_retuned"] is False
        and spatial_audit["historical_metrics_exclude_policy"] is True
        and spatial_audit["supplementary_calibration"]["primary_forecast_replaced"] is False
    )
    record("spatial effects: frozen primary model retained", spatial_flags, spatial_flags)

    properties = json.loads(
        (
            outputs
            / "audited_selected_policy_tensor"
            / "model_property_audit.json"
        ).read_text(encoding="utf-8")
    )
    for key in (
        "nonnegative_factors_all_seeds",
        "kruskal_sufficient_condition_all_seeds",
        "share_cp_daily_mass_matches_calendar",
    ):
        record(f"model property: {key}", properties.get(key), bool(properties.get(key)))

    moran = pd.read_csv(
        outputs
        / "audited_spatiotemporal_aiii"
        / "geographic_contiguity_moran.csv"
    )
    moran_complete = set(moran["margin"]) == {"pickup", "dropoff"} and bool(
        (moran["permutation_p_two_sided"] <= 0.001).all()
    )
    record("geographic Moran diagnostics complete", moran.to_dict("records"), moran_complete)

    if args.require_265:
        zone_eval = load_results("audited_rolling_evaluation_265zone")
        frozen_specs = cp_specs[:2]
        for spec in frozen_specs:
            for variant in (spec, f"hiercal365_{spec}"):
                rows = zone_eval[zone_eval["model_spec"].eq(variant)]
                complete = len(rows) == 33 and rows["target_month"].nunique() == 11 and rows["seed"].nunique() == 3
                record(f"265-zone {variant}: 11 folds x 3 seeds", len(rows), complete)

        robustness_dir = outputs / "audited_zone_resolution_robustness"
        resolution_summary = pd.read_csv(robustness_dir / "model_summary.csv")
        expected_pairs = {
            (zone_level, spec)
            for zone_level in (20, 265)
            for spec in frozen_specs
        }
        observed_pairs = set(
            resolution_summary[["zone_level", "model_spec"]]
            .itertuples(index=False, name=None)
        )
        numeric = resolution_summary.select_dtypes(include=["number"])
        record(
            "20/265-zone robustness summary complete and finite",
            sorted(observed_pairs),
            observed_pairs == expected_pairs
            and resolution_summary["folds"].eq(11).all()
            and np.isfinite(numeric.to_numpy()).all(),
        )
        resolution_audit = json.loads(
            (robustness_dir / "run_audit.json").read_text(encoding="utf-8")
        )
        record(
            "20/265-zone robustness audit complete",
            resolution_audit.get("complete"),
            resolution_audit.get("complete") is True,
        )

    result = pd.DataFrame(checks)
    destination = outputs / "publication_validation_checks.csv"
    result.to_csv(destination, index=False)
    print(result.to_string(index=False))
    if not result["passed"].all():
        failed = result[~result["passed"]][["check", "value"]]
        raise SystemExit(f"publication validation failed\n{failed.to_string(index=False)}")


if __name__ == "__main__":
    main()
