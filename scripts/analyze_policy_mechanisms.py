#!/usr/bin/env python3
"""Run leakage-free spatial, trip-distance, and travel-time diagnostics.

The analysis uses the same 27-day information gap and 28-day target as the
main rolling experiment. It compares February 2025 with eleven 2024 placebo
targets. These diagnostics describe forecast discrepancies and do not identify
causal effects.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import rolling_tensor_backtest as rolling


REPO_DIR = Path(__file__).resolve().parents[1]
TARGETS = [f"2024-{month:02d}" for month in range(2, 13)] + ["2025-02"]
DISTANCE_GROUPS = ("0_to_1_mile", "over_1_mile", "invalid_or_zero")
SPEED_FILTERS = {
    "strict_120m_60mph": (1.0, 120.0, 60.0),
    "primary_180m_80mph": (1.0, 180.0, 80.0),
    "relaxed_240m_100mph": (0.5, 240.0, 100.0),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_DIR / "data" / "raw")
    parser.add_argument(
        "--daily-cache",
        type=Path,
        default=REPO_DIR / "data" / "processed" / "daily_od_20zone_2021_2025.parquet",
    )
    parser.add_argument("--mapping", type=Path, default=rolling.DEFAULT_MAPPING)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_policy_mechanisms",
    )
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser.parse_args()


def raw_months() -> list[str]:
    return [
        str(period)
        for period in pd.period_range(start="2022-01", end="2025-02", freq="M")
    ]


def flow_labels(pickup_inside: np.ndarray, dropoff_inside: np.ndarray) -> np.ndarray:
    return np.select(
        [
            pickup_inside & dropoff_inside,
            pickup_inside ^ dropoff_inside,
            ~pickup_inside & ~dropoff_inside,
        ],
        ["inside_to_inside", "cross_boundary", "outside_to_outside"],
        default="unclassified",
    )


def build_raw_caches(
    data_dir: Path, mapping_path: Path, output_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    mapping = pd.read_csv(mapping_path).sort_values("LocationID")
    expected_ids = np.arange(1, rolling.N_TAXI_ZONES + 1)
    if not np.array_equal(mapping["LocationID"].to_numpy(), expected_ids):
        raise ValueError("mapping must contain sorted LocationIDs 1 through 265")
    inside = mapping["is_inside_crz"].astype(bool).to_numpy()
    distance_parts: list[pd.DataFrame] = []
    speed_parts: list[pd.DataFrame] = []
    raw_rows = 0
    valid_rows = 0

    for month in raw_months():
        path = data_dir / f"yellow_tripdata_{month}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"missing required input: {path}")
        raw = pd.read_parquet(
            path,
            columns=[
                "tpep_pickup_datetime",
                "tpep_dropoff_datetime",
                "PULocationID",
                "DOLocationID",
                "trip_distance",
            ],
        )
        pickup_time = pd.to_datetime(raw["tpep_pickup_datetime"], errors="coerce")
        dropoff_time = pd.to_datetime(raw["tpep_dropoff_datetime"], errors="coerce")
        pickup = pd.to_numeric(raw["PULocationID"], errors="coerce")
        dropoff = pd.to_numeric(raw["DOLocationID"], errors="coerce")
        distance = pd.to_numeric(raw["trip_distance"], errors="coerce")
        duration = (dropoff_time - pickup_time).dt.total_seconds() / 60.0
        month_start = pd.Period(month, freq="M").start_time
        month_end = month_start + pd.offsets.MonthBegin(1)
        valid = (
            pickup_time.notna()
            & pickup.between(1, rolling.N_TAXI_ZONES)
            & dropoff.between(1, rolling.N_TAXI_ZONES)
            & pickup_time.ge(month_start)
            & pickup_time.lt(month_end)
        )
        valid_index = np.flatnonzero(valid.to_numpy())
        pickup_inside = inside[pickup.iloc[valid_index].astype(int).to_numpy() - 1]
        dropoff_inside = inside[dropoff.iloc[valid_index].astype(int).to_numpy() - 1]
        flows = flow_labels(pickup_inside, dropoff_inside)
        selected_distance = distance.iloc[valid_index].to_numpy(np.float64)
        finite_distance = np.isfinite(selected_distance)
        distance_groups = np.select(
            [
                finite_distance & (selected_distance > 0) & (selected_distance <= 1),
                finite_distance & (selected_distance > 1),
            ],
            DISTANCE_GROUPS[:2],
            default=DISTANCE_GROUPS[2],
        )
        dates = pickup_time.iloc[valid_index].dt.floor("D").to_numpy()
        distance_frame = pd.DataFrame(
            {"date": dates, "flow_class": flows, "distance_group": distance_groups}
        )
        distance_parts.append(
            distance_frame.groupby(
                ["date", "flow_class", "distance_group"], observed=True
            )
            .size()
            .rename("trips")
            .reset_index()
        )

        selected_duration = duration.iloc[valid_index].to_numpy(np.float64)
        implied_speed = np.divide(
            60.0 * selected_distance,
            selected_duration,
            out=np.full_like(selected_distance, np.inf),
            where=selected_duration > 0,
        )
        for filter_name, (minimum_minutes, maximum_minutes, maximum_speed) in SPEED_FILTERS.items():
            keep = (
                finite_distance
                & np.isfinite(selected_duration)
                & (selected_distance > 0)
                & (selected_duration >= minimum_minutes)
                & (selected_duration <= maximum_minutes)
                & (implied_speed <= maximum_speed)
            )
            speed_frame = pd.DataFrame(
                {
                    "date": dates[keep],
                    "filter": filter_name,
                    "minutes": selected_duration[keep],
                    "miles": selected_distance[keep],
                }
            )
            summary = (
                speed_frame.groupby(["date", "filter"], observed=True)
                .agg(minutes=("minutes", "sum"), miles=("miles", "sum"), trips=("miles", "size"))
                .reset_index()
            )
            speed_parts.append(summary)

        raw_rows += len(raw)
        valid_rows += len(valid_index)
        print(f"processed {month}: raw={len(raw):,}, valid={len(valid_index):,}", flush=True)

    distance_daily = (
        pd.concat(distance_parts, ignore_index=True)
        .groupby(["date", "flow_class", "distance_group"], as_index=False)["trips"]
        .sum()
        .sort_values(["date", "flow_class", "distance_group"])
    )
    speed_daily = (
        pd.concat(speed_parts, ignore_index=True)
        .groupby(["date", "filter"], as_index=False)[["minutes", "miles", "trips"]]
        .sum()
        .sort_values(["date", "filter"])
    )
    distance_daily.to_csv(output_dir / "distance_flow_daily_cache.csv", index=False)
    speed_daily.to_csv(output_dir / "travel_time_daily_cache.csv", index=False)
    return distance_daily, speed_daily, {"raw_rows": raw_rows, "valid_rows": valid_rows}


def load_or_build_raw_caches(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    distance_path = args.output_dir / "distance_flow_daily_cache.csv"
    speed_path = args.output_dir / "travel_time_daily_cache.csv"
    if args.rebuild_cache or not distance_path.exists() or not speed_path.exists():
        return build_raw_caches(args.data_dir, args.mapping, args.output_dir)
    distance_daily = pd.read_csv(distance_path, parse_dates=["date"])
    speed_daily = pd.read_csv(speed_path, parse_dates=["date"])
    audit_path = args.output_dir / "run_audit.json"
    prior_audit = (
        json.loads(audit_path.read_text(encoding="utf-8"))
        if audit_path.exists()
        else {}
    )
    return distance_daily, speed_daily, {
        "raw_rows": int(prior_audit.get("raw_rows", -1)),
        "valid_rows": int(distance_daily["trips"].sum()),
    }


def target_dates(target: str) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    start = pd.Period(target, freq="M").start_time.normalize()
    end = start + pd.Timedelta(days=28)
    cutoff = start - pd.Timedelta(days=27)
    return start, end, cutoff


def seasonal_count_result(series: pd.Series, target: str) -> dict[str, float]:
    start, end, cutoff = target_dates(target)
    series = series.sort_index()
    current_calibration = series.loc[
        (series.index >= cutoff - pd.Timedelta(days=28)) & (series.index < cutoff)
    ].sum()
    prior_calibration = series.loc[
        (series.index >= cutoff - pd.Timedelta(days=392))
        & (series.index < cutoff - pd.Timedelta(days=364))
    ].sum()
    if prior_calibration <= 0:
        raise ValueError(f"zero prior calibration total for {target}")
    scale = float(current_calibration / prior_calibration)
    actual = series.loc[(series.index >= start) & (series.index < end)].to_numpy()
    prior = series.loc[
        (series.index >= start - pd.Timedelta(days=364))
        & (series.index < end - pd.Timedelta(days=364))
    ].to_numpy()
    if len(actual) != 28 or len(prior) != 28:
        raise ValueError(f"incomplete target or lagged window for {target}")
    predicted = prior * scale
    actual_total = float(actual.sum())
    predicted_total = float(predicted.sum())
    return {
        "actual": actual_total,
        "predicted": predicted_total,
        "observed_minus_predicted_percent": 100.0
        * (actual_total - predicted_total)
        / actual_total,
        "daily_wape_percent": 100.0 * np.abs(actual - predicted).sum() / actual_total,
        "calibration_scale": scale,
    }


def distance_placebos(distance_daily: pd.DataFrame) -> pd.DataFrame:
    daily = distance_daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    all_flows = daily.groupby(["date", "distance_group"], as_index=False)["trips"].sum()
    all_flows["flow_class"] = "all"
    daily = pd.concat([daily, all_flows], ignore_index=True)
    dates = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    rows = []
    for (flow_class, distance_group), group in daily.groupby(
        ["flow_class", "distance_group"], observed=True
    ):
        series = group.set_index("date")["trips"].reindex(dates, fill_value=0)
        for target in TARGETS:
            rows.append(
                {
                    "target_month": target,
                    "flow_class": flow_class,
                    "distance_group": distance_group,
                    **seasonal_count_result(series, target),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["target_month", "flow_class", "distance_group"]
    )


def speed_placebos(speed_daily: pd.DataFrame) -> pd.DataFrame:
    daily = speed_daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    rows = []
    for filter_name, group in daily.groupby("filter", observed=True):
        group = group.set_index("date").sort_index()
        for target in TARGETS:
            start, end, cutoff = target_dates(target)
            current = group.loc[
                (group.index >= cutoff - pd.Timedelta(days=28)) & (group.index < cutoff)
            ]
            prior_calibration = group.loc[
                (group.index >= cutoff - pd.Timedelta(days=392))
                & (group.index < cutoff - pd.Timedelta(days=364))
            ]
            current_rate = float(current["minutes"].sum() / current["miles"].sum())
            prior_rate = float(
                prior_calibration["minutes"].sum()
                / prior_calibration["miles"].sum()
            )
            scale = current_rate / prior_rate
            actual = group.loc[(group.index >= start) & (group.index < end)]
            prior = group.loc[
                (group.index >= start - pd.Timedelta(days=364))
                & (group.index < end - pd.Timedelta(days=364))
            ]
            observed_minutes_per_mile = float(
                actual["minutes"].sum() / actual["miles"].sum()
            )
            predicted_minutes_per_mile = float(
                prior["minutes"].sum() / prior["miles"].sum() * scale
            )
            rows.append(
                {
                    "target_month": target,
                    "filter": filter_name,
                    "included_trips": int(actual["trips"].sum()),
                    "observed_minutes_per_mile": observed_minutes_per_mile,
                    "predicted_minutes_per_mile": predicted_minutes_per_mile,
                    "observed_speed_mph": 60.0 / observed_minutes_per_mile,
                    "predicted_speed_mph": 60.0 / predicted_minutes_per_mile,
                    "minutes_per_mile_gap_percent": 100.0
                    * (observed_minutes_per_mile - predicted_minutes_per_mile)
                    / observed_minutes_per_mile,
                    "speed_gap_percent_of_forecast": 100.0
                    * ((60.0 / observed_minutes_per_mile) / (60.0 / predicted_minutes_per_mile) - 1.0),
                    "calibration_scale": scale,
                }
            )
    return pd.DataFrame(rows).sort_values(["target_month", "filter"])


def graph_flow_placebos(daily_cache: pd.DataFrame, mapping_path: Path) -> pd.DataFrame:
    daily = daily_cache.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    mapping = pd.read_csv(mapping_path).sort_values("LocationID")
    group_meta = (
        mapping.sort_values("aggregated_group_id")
        .drop_duplicates("aggregated_group_id")
        .sort_values("aggregated_group_id")
    )
    inside = group_meta["is_inside_crz"].astype(bool).to_numpy()
    definitions = {
        "inside_to_inside": np.outer(inside, inside),
        "outside_to_inside": np.outer(~inside, inside),
        "inside_to_outside": np.outer(inside, ~inside),
        "outside_to_outside": np.outer(~inside, ~inside),
        "endpoint_touches_crz": np.logical_or(inside[:, None], inside[None, :]),
    }
    rows = []
    for target in TARGETS:
        window = rolling.make_backtest_window(target, train_days=365)
        actual, _ = rolling.dense_actual(
            daily, window.target_start, window.target_end_exclusive, 20
        )
        seasonal_result = rolling.seasonal_yoy_baseline(daily, window, 20)
        if seasonal_result is None:
            raise ValueError(f"seasonal forecast unavailable for {target}")
        seasonal, _ = seasonal_result
        graph, _, _ = rolling.graph_calendar_ridge_baseline(
            daily, window, 20, spatial_alpha=0.1, ridge=1.0
        )
        prediction = rolling.convex_forecast_ensemble(seasonal, graph, 0.3)
        for flow_class, mask in definitions.items():
            flow_actual = actual[mask, :]
            flow_prediction = prediction[mask, :]
            actual_total = float(flow_actual.sum())
            predicted_total = float(flow_prediction.sum())
            actual_daily = flow_actual.sum(axis=0)
            predicted_daily = flow_prediction.sum(axis=0)
            rows.append(
                {
                    "target_month": target,
                    "flow_class": flow_class,
                    "actual": actual_total,
                    "predicted": predicted_total,
                    "observed_minus_predicted_percent": 100.0
                    * (actual_total - predicted_total)
                    / actual_total,
                    "daily_wape_percent": 100.0
                    * np.abs(actual_daily - predicted_daily).sum()
                    / actual_total,
                }
            )
    return pd.DataFrame(rows).sort_values(["target_month", "flow_class"])


def rank_summary(name: str, policy_value: float, historical: pd.Series) -> dict[str, float | int | str]:
    values = historical.to_numpy(np.float64)
    ascending_rank = 1 + int(np.sum(values < policy_value))
    return {
        "diagnostic": name,
        "policy_value": policy_value,
        "historical_mean": float(np.mean(values)),
        "historical_min": float(np.min(values)),
        "historical_max": float(np.max(values)),
        "policy_rank_ascending": ascending_rank,
        "origins_including_policy": len(values) + 1,
        "historical_origins": len(values),
    }


def mechanism_summary(
    distance: pd.DataFrame, speed: pd.DataFrame, flow: pd.DataFrame
) -> pd.DataFrame:
    summaries = []

    flow_wide = flow.pivot(
        index="target_month", columns="flow_class", values="observed_minus_predicted_percent"
    )
    flow_contrast = flow_wide["endpoint_touches_crz"] - flow_wide["outside_to_outside"]
    summaries.append(
        rank_summary(
            "endpoint_touches_minus_outside_gap_pp",
            float(flow_contrast.loc["2025-02"]),
            flow_contrast.drop(index="2025-02"),
        )
    )

    distance_wide = distance[
        distance["distance_group"].isin(DISTANCE_GROUPS[:2])
    ].pivot(
        index=["target_month", "flow_class"],
        columns="distance_group",
        values="observed_minus_predicted_percent",
    )
    distance_contrast = (
        distance_wide["0_to_1_mile"] - distance_wide["over_1_mile"]
    ).rename("short_minus_long_gap_pp")
    for flow_class in ("all", "inside_to_inside", "outside_to_outside"):
        selected = distance_contrast.xs(flow_class, level="flow_class")
        summaries.append(
            rank_summary(
                f"short_minus_long_gap_pp:{flow_class}",
                float(selected.loc["2025-02"]),
                selected.drop(index="2025-02"),
            )
        )

    primary_speed = speed[speed["filter"].eq("primary_180m_80mph")].set_index(
        "target_month"
    )
    summaries.append(
        rank_summary(
            "minutes_per_mile_gap_percent",
            float(primary_speed.loc["2025-02", "minutes_per_mile_gap_percent"]),
            primary_speed.drop(index="2025-02")["minutes_per_mile_gap_percent"],
        )
    )
    return pd.DataFrame(summaries)


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    distance_daily, speed_daily, raw_audit = load_or_build_raw_caches(args)
    daily_cache = pd.read_parquet(args.daily_cache)
    daily_cache["date"] = pd.to_datetime(daily_cache["date"])

    raw_daily_totals = distance_daily.groupby("date")["trips"].sum().sort_index()
    cached_daily_totals = daily_cache.groupby("date")["trips"].sum().sort_index()
    overlap = raw_daily_totals.index.intersection(cached_daily_totals.index)
    cache_totals_match = bool(
        np.array_equal(
            raw_daily_totals.loc[overlap].to_numpy(),
            cached_daily_totals.loc[overlap].to_numpy(),
        )
    )
    if not cache_totals_match:
        raise ValueError("raw diagnostic counts do not match the daily OD cache")

    distance_results = distance_placebos(distance_daily)
    speed_results = speed_placebos(speed_daily)
    flow_results = graph_flow_placebos(daily_cache, args.mapping)
    summary = mechanism_summary(distance_results, speed_results, flow_results)
    distance_results.to_csv(args.output_dir / "distance_placebo_results.csv", index=False)
    speed_results.to_csv(args.output_dir / "travel_time_placebo_results.csv", index=False)
    flow_results.to_csv(args.output_dir / "crz_flow_placebo_results.csv", index=False)
    summary.to_csv(args.output_dir / "mechanism_summary.csv", index=False)

    february_distance = distance_results[
        distance_results["target_month"].eq("2025-02")
        & distance_results["flow_class"].eq("all")
    ]
    february_speed = speed_results[
        speed_results["target_month"].eq("2025-02")
        & speed_results["filter"].eq("primary_180m_80mph")
    ].iloc[0]
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_months": raw_months(),
        "target_months": TARGETS,
        "gap_days": 27,
        "horizon_days": 28,
        "distance_groups": {
            "0_to_1_mile": "0 < trip_distance <= 1 mile",
            "over_1_mile": "trip_distance > 1 mile",
            "invalid_or_zero": "missing, nonfinite, or nonpositive trip_distance",
        },
        "speed_filters": {
            name: {
                "minimum_duration_minutes": values[0],
                "maximum_duration_minutes": values[1],
                "maximum_implied_speed_mph": values[2],
            }
            for name, values in SPEED_FILTERS.items()
        },
        "distance_series_use_group_specific_pre_cutoff_scale": True,
        "travel_time_weighting": "total recorded minutes divided by total recorded miles",
        "flow_model": "seasonal_graph_s0.1_q0.3_w365",
        "flow_model_selected_on_2023": True,
        "cache_totals_match_daily_od": cache_totals_match,
        "raw_rows": raw_audit["raw_rows"],
        "valid_rows": raw_audit["valid_rows"],
        "february_2025_valid_rows": int(february_distance["actual"].sum()),
        "february_2025_speed_rows": int(february_speed["included_trips"]),
        "interpretation": "descriptive forecast diagnostics; not identified causal effects",
    }
    (args.output_dir / "run_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
