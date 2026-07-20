#!/usr/bin/env python3
"""Produce paper-ready spatial and temporal diagnostics for February 2025.

The exported quantities are model discrepancies (observed minus predicted),
not identified causal effects.  The default prediction is the audited
coarse-to-fine hourly counterfactual, whose daily totals conserve mass exactly.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
import pandas as pd
import shapefile
from shapely.geometry import shape as shapely_shape

import rolling_tensor_backtest as rolling


REPO_DIR = Path(__file__).resolve().parents[1]
FEBRUARY_START = pd.Timestamp("2025-02-01")
FEBRUARY_END = pd.Timestamp("2025-03-01")
POLICY_CUTOFF = pd.Timestamp("2025-01-05")
CRZ_IDS = np.array(
    [
        4, 12, 13, 45, 48, 50, 68, 79, 87, 88, 90, 100, 107, 113, 114,
        125, 137, 144, 148, 158, 161, 162, 163, 164, 170, 186, 209, 211,
        224, 229, 230, 231, 232, 233, 234, 246, 249, 261,
    ],
    dtype=np.int64,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction-npz",
        type=Path,
        default=REPO_DIR
        / "outputs"
        / "audited_prepolicy_aiii_rank12"
        / "disaggregated_hourly_counterfactual_february.npz",
    )
    parser.add_argument(
        "--february-parquet",
        type=Path,
        default=REPO_DIR / "data" / "raw" / "yellow_tripdata_2025-02.parquet",
    )
    parser.add_argument(
        "--daily-cache",
        type=Path,
        default=REPO_DIR / "data" / "processed" / "daily_od_20zone_2022_2025.parquet",
    )
    parser.add_argument("--mapping", type=Path, default=rolling.DEFAULT_MAPPING)
    parser.add_argument(
        "--taxi-zone-shapefile",
        type=Path,
        default=REPO_DIR
        / "data"
        / "spatial"
        / "taxi_zones"
        / "taxi_zones"
        / "taxi_zones.shp",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "audited_spatiotemporal_aiii",
    )
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--seed", type=int, default=20250701)
    return parser.parse_args()


def load_hourly_prediction(path: Path) -> tuple[np.ndarray, pd.DatetimeIndex]:
    with np.load(path) as artifact:
        prediction = artifact["hourly_prediction"].astype(np.float64)
        indices = artifact["february_time_indices"].astype(np.int64)
    timestamps = pd.date_range(FEBRUARY_START, FEBRUARY_END, freq="h", inclusive="left")
    if prediction.shape != (rolling.N_TAXI_ZONES, rolling.N_TAXI_ZONES, len(timestamps)):
        raise ValueError(f"unexpected prediction shape: {prediction.shape}")
    if len(indices) != len(timestamps):
        raise ValueError("prediction does not contain all February hours")
    if not np.isfinite(prediction).all() or np.any(prediction < 0):
        raise ValueError("prediction must be finite and nonnegative")
    return prediction, timestamps


def load_hourly_actual(path: Path) -> tuple[pd.DataFrame, int, int]:
    raw = pd.read_parquet(path, columns=list(rolling.REQUIRED_COLUMNS))
    timestamp = pd.to_datetime(raw["tpep_pickup_datetime"], errors="coerce")
    pickup = pd.to_numeric(raw["PULocationID"], errors="coerce")
    dropoff = pd.to_numeric(raw["DOLocationID"], errors="coerce")
    valid = (
        timestamp.ge(FEBRUARY_START)
        & timestamp.lt(FEBRUARY_END)
        & pickup.between(1, rolling.N_TAXI_ZONES)
        & dropoff.between(1, rolling.N_TAXI_ZONES)
    )
    frame = pd.DataFrame(
        {
            "pickup": pickup.loc[valid].astype(np.int64).to_numpy() - 1,
            "dropoff": dropoff.loc[valid].astype(np.int64).to_numpy() - 1,
            "hour": ((timestamp.loc[valid] - FEBRUARY_START).dt.total_seconds() // 3600)
            .astype(np.int64)
            .to_numpy(),
        }
    )
    grouped = (
        frame.groupby(["pickup", "dropoff", "hour"], observed=True)
        .size()
        .rename("observed")
        .reset_index()
    )
    return grouped, len(raw), int(valid.sum())


def actual_marginals(
    grouped: pd.DataFrame, n_hours: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hourly = np.bincount(
        grouped["hour"].to_numpy(np.int64),
        weights=grouped["observed"].to_numpy(np.float64),
        minlength=n_hours,
    )
    pickup = np.bincount(
        grouped["pickup"].to_numpy(np.int64),
        weights=grouped["observed"].to_numpy(np.float64),
        minlength=rolling.N_TAXI_ZONES,
    )
    dropoff = np.bincount(
        grouped["dropoff"].to_numpy(np.int64),
        weights=grouped["observed"].to_numpy(np.float64),
        minlength=rolling.N_TAXI_ZONES,
    )
    flat = (
        grouped["pickup"].to_numpy(np.int64) * rolling.N_TAXI_ZONES
        + grouped["dropoff"].to_numpy(np.int64)
    )
    od = np.bincount(
        flat,
        weights=grouped["observed"].to_numpy(np.float64),
        minlength=rolling.N_TAXI_ZONES**2,
    ).reshape(rolling.N_TAXI_ZONES, rolling.N_TAXI_ZONES)
    return hourly, pickup, dropoff, od


def safe_percent_gap(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    result = np.full(np.broadcast_shapes(observed.shape, predicted.shape), np.nan)
    np.divide(
        100.0 * (observed - predicted),
        observed,
        out=result,
        where=observed > 0,
    )
    return result


def aggregate_matrix(matrix: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    result = np.zeros((n_groups, n_groups), dtype=np.float64)
    pickup, dropoff = np.indices(matrix.shape)
    np.add.at(result, (groups[pickup.ravel()], groups[dropoff.ravel()]), matrix.ravel())
    return result


def crz_flow_rows(observed: np.ndarray, predicted: np.ndarray) -> list[dict]:
    inside = np.zeros(rolling.N_TAXI_ZONES, dtype=bool)
    inside[CRZ_IDS - 1] = True
    rows = []
    definitions = {
        "inside_to_inside": (inside, inside),
        "outside_to_inside": (~inside, inside),
        "inside_to_outside": (inside, ~inside),
        "outside_to_outside": (~inside, ~inside),
    }
    for label, (pickup_mask, dropoff_mask) in definitions.items():
        actual = float(observed[np.ix_(pickup_mask, dropoff_mask)].sum())
        counterfactual = float(predicted[np.ix_(pickup_mask, dropoff_mask)].sum())
        rows.append(
            {
                "flow_class": label,
                "observed": actual,
                "predicted_counterfactual": counterfactual,
                "observed_minus_predicted": actual - counterfactual,
                "gap_percent_of_observed": 100.0 * (actual - counterfactual) / actual,
                "observed_share": actual / observed.sum(),
            }
        )
    return rows


def mobility_graph_from_daily_cache(path: Path) -> rolling.Graph:
    daily = pd.read_parquet(path)
    daily["date"] = pd.to_datetime(daily["date"])
    # The cached 20-zone data cannot recover zone-level edges.  Use a fixed
    # group-level mobility graph for inference on the 20 spatial aggregates.
    selected = daily[
        daily["date"].ge(POLICY_CUTOFF - pd.Timedelta(days=35))
        & daily["date"].lt(POLICY_CUTOFF)
    ].copy()
    dates = pd.date_range(POLICY_CUTOFF - pd.Timedelta(days=35), periods=35, freq="D")
    tensor = rolling.SparseDailyTensor(
        pickup=selected["pickup"].to_numpy(np.int64),
        dropoff=selected["dropoff"].to_numpy(np.int64),
        day=selected["date"].map(pd.Series(np.arange(35), index=dates)).to_numpy(np.int64),
        values=selected["trips"].to_numpy(np.float64),
        dates=dates,
        n_zones=20,
        value_scale=1.0,
    )
    return rolling.build_mobility_graph(tensor)


def moran_permutation(
    values: np.ndarray, adjacency: np.ndarray, permutations: int, seed: int
) -> dict[str, float]:
    finite = np.isfinite(values)
    x = values[finite].astype(np.float64)
    w = adjacency[np.ix_(finite, finite)].astype(np.float64)
    np.fill_diagonal(w, 0.0)
    total_weight = float(w.sum())
    centered = x - x.mean()
    denominator = float(centered @ centered)
    if len(x) < 3 or total_weight <= 0 or denominator <= 0:
        return {"moran_i": np.nan, "permutation_p_two_sided": np.nan}

    def statistic(sample: np.ndarray) -> float:
        z = sample - sample.mean()
        return float(len(sample) / total_weight * (z @ w @ z) / (z @ z))

    observed = statistic(x)
    rng = np.random.default_rng(seed)
    null = np.array([statistic(rng.permutation(x)) for _ in range(permutations)])
    p_value = (1.0 + np.count_nonzero(np.abs(null) >= abs(observed))) / (
        permutations + 1.0
    )
    return {
        "moran_i": observed,
        "permutation_p_two_sided": float(p_value),
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
    }


def load_geometries(path: Path) -> dict[int, object]:
    reader = shapefile.Reader(str(path))
    result = {}
    for item in reader.iterShapeRecords():
        record = item.record.as_dict()
        location_id = int(record.get("LocationID", record.get("LocationID".upper())))
        geometry = shapely_shape(item.shape.__geo_interface__)
        if not geometry.is_valid:
            geometry = geometry.buffer(0)
        result[location_id] = geometry
    if set(result) != set(range(1, 264)):
        raise ValueError(
            "taxi-zone shapefile must contain geographic LocationIDs 1 through 263; "
            "IDs 264 and 265 are non-geographic unknown categories"
        )
    return result


def geographic_adjacency(geometries: dict[int, object]) -> np.ndarray:
    adjacency = np.zeros((rolling.N_TAXI_ZONES, rolling.N_TAXI_ZONES), dtype=np.float64)
    for left in range(1, rolling.N_TAXI_ZONES + 1):
        if left not in geometries:
            continue
        left_geometry = geometries[left]
        for right in range(left + 1, rolling.N_TAXI_ZONES + 1):
            if right not in geometries:
                continue
            right_geometry = geometries[right]
            if left_geometry.touches(right_geometry) or left_geometry.distance(right_geometry) <= 1.0:
                adjacency[left - 1, right - 1] = 1.0
                adjacency[right - 1, left - 1] = 1.0
    return adjacency


def geometry_patches(geometry: object) -> list[MplPolygon]:
    polygons = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
    return [MplPolygon(np.asarray(polygon.exterior.coords), closed=True) for polygon in polygons]


def plot_zone_maps(
    zone_frame: pd.DataFrame,
    geometries: dict[int, object],
    output: Path,
    minimum_observed: float = 1000.0,
) -> None:
    columns = [
        ("pickup_gap_percent_of_observed", "pickup_observed", "Pickup-zone discrepancy"),
        ("dropoff_gap_percent_of_observed", "dropoff_observed", "Drop-off-zone discrepancy"),
    ]
    all_active_values = []
    for value_column, observed_column, _ in columns:
        active = zone_frame[observed_column].ge(minimum_observed)
        all_active_values.extend(zone_frame.loc[active, value_column].dropna().tolist())
    bound = max(float(np.quantile(np.abs(all_active_values), 0.95)), 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    crz_set = set(CRZ_IDS.tolist())
    image = None
    for ax, (value_column, observed_column, title) in zip(axes, columns):
        active_patches, active_values, inactive_patches, crz_patches = [], [], [], []
        for _, row in zone_frame.iterrows():
            location_id = int(row["LocationID"])
            if location_id not in geometries:
                continue
            patches = geometry_patches(geometries[location_id])
            if row[observed_column] >= minimum_observed and np.isfinite(row[value_column]):
                active_patches.extend(patches)
                active_values.extend([row[value_column]] * len(patches))
            else:
                inactive_patches.extend(patches)
            if location_id in crz_set:
                crz_patches.extend(geometry_patches(geometries[location_id]))
        if inactive_patches:
            ax.add_collection(
                PatchCollection(
                    inactive_patches,
                    facecolor="#d9d9d9",
                    edgecolor="white",
                    linewidth=0.15,
                )
            )
        collection = PatchCollection(
            active_patches,
            cmap="RdBu_r",
            edgecolor="white",
            linewidth=0.15,
        )
        collection.set_array(np.asarray(active_values))
        collection.set_clim(-bound, bound)
        ax.add_collection(collection)
        image = collection
        ax.add_collection(
            PatchCollection(crz_patches, facecolor="none", edgecolor="black", linewidth=0.45)
        )
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(title)
    colorbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.01)
    colorbar.set_label("Observed minus counterfactual (% of observed)")
    fig.suptitle(
        f"February 2025 taxi-zone discrepancies (gray: <{minimum_observed:,.0f} observed trips)",
        y=0.96,
    )
    fig.savefig(output, dpi=260, bbox_inches="tight")
    plt.close(fig)


def plot_daily(hourly: pd.DataFrame, output: Path) -> None:
    daily = (
        hourly.assign(date=hourly["timestamp"].dt.floor("D"))
        .groupby("date", as_index=False)[["observed", "predicted_counterfactual"]]
        .sum()
    )
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(daily["date"], daily["observed"], label="Observed", linewidth=2)
    ax.plot(
        daily["date"],
        daily["predicted_counterfactual"],
        label="Counterfactual forecast",
        linewidth=2,
    )
    ax.set_ylabel("Valid yellow-taxi trips per day")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output, dpi=240)
    plt.close(fig)


def plot_weekday_hour(temporal: pd.DataFrame, output: Path) -> None:
    matrix = temporal.pivot(index="weekday", columns="hour_of_day", values="gap_percent_of_observed")
    matrix = matrix.reindex(range(7))
    bound = float(np.nanpercentile(np.abs(matrix.to_numpy()), 97.5))
    bound = max(bound, 1.0)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    image = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-bound, vmax=bound)
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day")
    ax.set_title("Observed minus counterfactual (% of observed)")
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Gap (%)")
    fig.tight_layout()
    fig.savefig(output, dpi=240)
    plt.close(fig)


def temporal_period_table(hourly: pd.DataFrame) -> pd.DataFrame:
    weekday = hourly["weekday"].lt(5)
    hour = hourly["hour_of_day"]
    labels = np.full(len(hourly), "", dtype=object)
    labels[weekday & hour.between(7, 9)] = "weekday_am_peak_07_09"
    labels[weekday & hour.between(10, 15)] = "weekday_midday_10_15"
    labels[weekday & hour.between(16, 19)] = "weekday_pm_peak_16_19"
    labels[weekday & ((hour <= 6) | (hour >= 20))] = "weekday_overnight_20_06"
    labels[(~weekday) & hour.between(7, 19)] = "weekend_day_07_19"
    labels[(~weekday) & ((hour <= 6) | (hour >= 20))] = "weekend_night_20_06"
    if np.any(labels == ""):
        raise ValueError("temporal period classification left unassigned hours")
    result = (
        hourly.assign(period=labels)
        .groupby("period", as_index=False)[["observed", "predicted_counterfactual"]]
        .sum()
    )
    result["observed_minus_predicted"] = (
        result["observed"] - result["predicted_counterfactual"]
    )
    result["gap_percent_of_observed"] = safe_percent_gap(
        result["observed"].to_numpy(), result["predicted_counterfactual"].to_numpy()
    )
    result["observed_share"] = result["observed"] / result["observed"].sum()
    return result


def plot_od_heatmap(
    observed: np.ndarray,
    predicted: np.ndarray,
    names: list[str],
    output: Path,
) -> None:
    gap = safe_percent_gap(observed, predicted)
    bound = float(np.nanpercentile(np.abs(gap), 95))
    bound = max(bound, 1.0)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    image = ax.imshow(gap, cmap="RdBu_r", vmin=-bound, vmax=bound)
    labels = [name.replace("_", " ") for name in names]
    ax.set_xticks(range(len(names)), labels, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), labels, fontsize=7)
    ax.axvline(3.5, color="black", linewidth=1.2)
    ax.axhline(3.5, color="black", linewidth=1.2)
    ax.set_xlabel("Drop-off group")
    ax.set_ylabel("Pickup group")
    ax.set_title("February OD discrepancy: observed minus counterfactual (%)")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    colorbar.set_label("Gap (% of observed)")
    fig.tight_layout()
    fig.savefig(output, dpi=240)
    plt.close(fig)


def plot_group_bars(groups: pd.DataFrame, output: Path) -> None:
    ordered = groups.sort_values("pickup_gap_percent_of_observed")
    y = np.arange(len(ordered))
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
    axes[0].barh(y, ordered["pickup_gap_percent_of_observed"], color="#3b82f6")
    axes[1].barh(y, ordered["dropoff_gap_percent_of_observed"], color="#ef4444")
    axes[0].set_yticks(y, ordered["aggregated_group_name"].str.replace("_", " "), fontsize=8)
    axes[0].set_title("By pickup group")
    axes[1].set_title("By drop-off group")
    for ax in axes:
        ax.axvline(0, color="black", linewidth=0.8)
        ax.grid(axis="x", alpha=0.25)
        ax.set_xlabel("Observed minus counterfactual (% of observed)")
    fig.tight_layout()
    fig.savefig(output, dpi=240)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction, timestamps = load_hourly_prediction(args.prediction_npz)
    grouped, raw_rows, valid_rows = load_hourly_actual(args.february_parquet)
    observed_hourly, observed_pickup, observed_dropoff, observed_od = actual_marginals(
        grouped, len(timestamps)
    )
    predicted_hourly = prediction.sum(axis=(0, 1))
    predicted_pickup = prediction.sum(axis=(1, 2))
    predicted_dropoff = prediction.sum(axis=(0, 2))
    predicted_od = prediction.sum(axis=2)
    if not np.isclose(predicted_hourly.sum(), prediction.sum(), rtol=1e-12):
        raise ValueError("prediction marginals do not conserve mass")

    hourly = pd.DataFrame(
        {
            "timestamp": timestamps,
            "observed": observed_hourly,
            "predicted_counterfactual": predicted_hourly,
        }
    )
    hourly["observed_minus_predicted"] = hourly["observed"] - hourly["predicted_counterfactual"]
    hourly["gap_percent_of_observed"] = safe_percent_gap(
        hourly["observed"].to_numpy(), hourly["predicted_counterfactual"].to_numpy()
    )
    hourly["weekday"] = hourly["timestamp"].dt.dayofweek
    hourly["hour_of_day"] = hourly["timestamp"].dt.hour
    hourly.to_csv(output_dir / "hourly_counterfactual_gaps.csv", index=False)

    temporal = (
        hourly.groupby(["weekday", "hour_of_day"], as_index=False)[
            ["observed", "predicted_counterfactual"]
        ]
        .sum()
    )
    temporal["observed_minus_predicted"] = temporal["observed"] - temporal["predicted_counterfactual"]
    temporal["gap_percent_of_observed"] = safe_percent_gap(
        temporal["observed"].to_numpy(), temporal["predicted_counterfactual"].to_numpy()
    )
    temporal.to_csv(output_dir / "weekday_hour_gaps.csv", index=False)
    temporal_period_table(hourly).to_csv(
        output_dir / "temporal_period_gaps.csv", index=False
    )

    mapping = pd.read_csv(args.mapping).sort_values("LocationID")
    groups = mapping["aggregated_group_id"].to_numpy(np.int64) - 1
    group_names = (
        mapping.sort_values("aggregated_group_id")
        .drop_duplicates("aggregated_group_id")["aggregated_group_name"]
        .tolist()
    )
    observed_group_od = aggregate_matrix(observed_od, groups, 20)
    predicted_group_od = aggregate_matrix(predicted_od, groups, 20)
    group_od_rows = []
    for pickup_group in range(20):
        for dropoff_group in range(20):
            observed = observed_group_od[pickup_group, dropoff_group]
            predicted = predicted_group_od[pickup_group, dropoff_group]
            group_od_rows.append(
                {
                    "pickup_group_id": pickup_group + 1,
                    "pickup_group_name": group_names[pickup_group],
                    "dropoff_group_id": dropoff_group + 1,
                    "dropoff_group_name": group_names[dropoff_group],
                    "observed": observed,
                    "predicted_counterfactual": predicted,
                    "observed_minus_predicted": observed - predicted,
                    "gap_percent_of_observed": 100.0 * (observed - predicted) / observed if observed else np.nan,
                }
            )
    pd.DataFrame(group_od_rows).to_csv(output_dir / "group_od_gaps.csv", index=False)

    group_rows = []
    for group in range(20):
        pickup_mask = groups == group
        pickup_observed = float(observed_pickup[pickup_mask].sum())
        pickup_predicted = float(predicted_pickup[pickup_mask].sum())
        dropoff_observed = float(observed_dropoff[pickup_mask].sum())
        dropoff_predicted = float(predicted_dropoff[pickup_mask].sum())
        group_rows.append(
            {
                "aggregated_group_id": group + 1,
                "aggregated_group_name": group_names[group],
                "is_inside_crz": bool(mapping.loc[mapping["aggregated_group_id"] == group + 1, "is_inside_crz"].iloc[0]),
                "pickup_observed": pickup_observed,
                "pickup_predicted": pickup_predicted,
                "pickup_observed_minus_predicted": pickup_observed - pickup_predicted,
                "pickup_gap_percent_of_observed": 100.0 * (pickup_observed - pickup_predicted) / pickup_observed,
                "dropoff_observed": dropoff_observed,
                "dropoff_predicted": dropoff_predicted,
                "dropoff_observed_minus_predicted": dropoff_observed - dropoff_predicted,
                "dropoff_gap_percent_of_observed": 100.0 * (dropoff_observed - dropoff_predicted) / dropoff_observed,
            }
        )
    group_frame = pd.DataFrame(group_rows)
    group_frame.to_csv(output_dir / "group_marginal_gaps.csv", index=False)

    crz = pd.DataFrame(crz_flow_rows(observed_od, predicted_od))
    crz.to_csv(output_dir / "crz_flow_gaps.csv", index=False)
    zone_frame = mapping[["LocationID", "zone_name", "borough", "is_inside_crz"]].copy()
    zone_frame["pickup_observed"] = observed_pickup
    zone_frame["pickup_predicted"] = predicted_pickup
    zone_frame["pickup_gap"] = observed_pickup - predicted_pickup
    zone_frame["pickup_gap_percent_of_observed"] = safe_percent_gap(observed_pickup, predicted_pickup)
    zone_frame["dropoff_observed"] = observed_dropoff
    zone_frame["dropoff_predicted"] = predicted_dropoff
    zone_frame["dropoff_gap"] = observed_dropoff - predicted_dropoff
    zone_frame["dropoff_gap_percent_of_observed"] = safe_percent_gap(observed_dropoff, predicted_dropoff)
    zone_frame.to_csv(output_dir / "zone_marginal_gaps.csv", index=False)

    graph = mobility_graph_from_daily_cache(args.daily_cache)
    group_pickup_residual = (
        group_frame["pickup_observed_minus_predicted"].to_numpy()
        / np.sqrt(group_frame["pickup_predicted"].to_numpy() + 1.0)
    )
    group_dropoff_residual = (
        group_frame["dropoff_observed_minus_predicted"].to_numpy()
        / np.sqrt(group_frame["dropoff_predicted"].to_numpy() + 1.0)
    )
    moran_rows = []
    for margin, values in (
        ("pickup", group_pickup_residual),
        ("dropoff", group_dropoff_residual),
    ):
        row = {"margin": margin, "permutations": args.permutations}
        row.update(moran_permutation(values, graph.adjacency, args.permutations, args.seed))
        moran_rows.append(row)
    pd.DataFrame(moran_rows).to_csv(output_dir / "mobility_graph_moran.csv", index=False)

    geometries = load_geometries(args.taxi_zone_shapefile)
    geographic = geographic_adjacency(geometries)
    geographic_rows = []
    for margin, observed, predicted in (
        ("pickup", observed_pickup, predicted_pickup),
        ("dropoff", observed_dropoff, predicted_dropoff),
    ):
        standardized = (observed - predicted) / np.sqrt(predicted + 1.0)
        row = {
            "margin": margin,
            "permutations": args.permutations,
            "undirected_edges": int(np.count_nonzero(np.triu(geographic, 1))),
        }
        row.update(
            moran_permutation(
                standardized, geographic, args.permutations, args.seed + 10_000
            )
        )
        geographic_rows.append(row)
    pd.DataFrame(geographic_rows).to_csv(
        output_dir / "geographic_contiguity_moran.csv", index=False
    )

    summary = {
        "raw_february_rows": raw_rows,
        "valid_february_rows": valid_rows,
        "observed_total": float(observed_hourly.sum()),
        "predicted_counterfactual_total": float(predicted_hourly.sum()),
        "observed_minus_predicted": float(observed_hourly.sum() - predicted_hourly.sum()),
        "gap_percent_of_observed": float(
            100.0 * (observed_hourly.sum() - predicted_hourly.sum()) / observed_hourly.sum()
        ),
        "prediction_hours": len(timestamps),
        "mass_conservation_error": float(abs(predicted_hourly.sum() - prediction.sum())),
        "interpretation": "model discrepancy; not an identified causal effect",
    }
    (output_dir / "spatiotemporal_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    plot_daily(hourly, output_dir / "daily_observed_vs_counterfactual.png")
    plot_weekday_hour(temporal, output_dir / "weekday_hour_gap_heatmap.png")
    plot_od_heatmap(
        observed_group_od,
        predicted_group_od,
        group_names,
        output_dir / "group_od_gap_heatmap.png",
    )
    plot_group_bars(group_frame, output_dir / "group_marginal_gap_bars.png")
    plot_zone_maps(zone_frame, geometries, output_dir / "taxi_zone_gap_maps.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
