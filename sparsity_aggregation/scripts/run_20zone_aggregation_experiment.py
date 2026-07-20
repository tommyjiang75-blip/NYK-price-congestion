#!/usr/bin/env python3
"""
20-zone aggregated tensor completion experiment for NYC congestion pricing.

All artifacts from this experiment are written under sparsity_aggregation/.
The aggregation keeps CRZ and non-CRZ LocationIDs in separate groups.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_DIR / "scripts"))
os.environ.setdefault(
    "MPLCONFIGDIR", str(REPO_DIR / "sparsity_aggregation" / ".matplotlib_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import nyc_congestion_pricing_continuous_time_tensor_completion as ct


GROUP_NAMES = {
    1: "CRZ_Manhattan_Lower",
    2: "CRZ_Manhattan_Midtown_West",
    3: "CRZ_Manhattan_Midtown_East",
    4: "CRZ_Manhattan_Other",
    5: "Manhattan_Outside_CRZ_South",
    6: "Manhattan_Outside_CRZ_Central",
    7: "Manhattan_Outside_CRZ_North",
    8: "Brooklyn_North",
    9: "Brooklyn_West",
    10: "Brooklyn_Central",
    11: "Brooklyn_South_East",
    12: "Queens_West",
    13: "Queens_Central",
    14: "Queens_East",
    15: "Queens_Airport_JFK_LGA",
    16: "Bronx_West",
    17: "Bronx_Central",
    18: "Bronx_East",
    19: "Staten_Island",
    20: "Airport_EWR_Unknown_Other",
}

N_GROUPS = 20
AGG_SHAPE = (N_GROUPS, N_GROUPS, ct.N_TIME)


@dataclass
class AggregatedSparse:
    pickup: np.ndarray
    dropoff: np.ndarray
    time_index: np.ndarray
    values: np.ndarray
    shape: tuple[int, int, int]
    value_scale: float


@dataclass
class AggregatedModel:
    pickup: np.ndarray
    dropoff: np.ndarray
    time_factor: np.ndarray
    outer_history: list[dict]
    inner_history: list[dict]
    initial_objective: float
    final_objective: float
    objective_reduction_pct: float
    runtime: dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 20-zone aggregation experiment.")
    parser.add_argument("--data-dir", type=Path, default=REPO_DIR / "data" / "raw")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR
        / "sparsity_aggregation"
        / "outputs"
        / "audited_aggregated_20zone_tensor",
    )
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20240624)
    return parser.parse_args()


def load_lookup() -> pd.DataFrame:
    lookup_path = REPO_DIR / "outputs" / "nyc_congestion_pricing_tensor_outputs" / "taxi_zone_lookup.csv"
    lookup = pd.read_csv(lookup_path)
    return lookup[lookup["LocationID"].between(1, ct.N_ZONES)].copy()


def contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    lower = text.lower()
    return any(keyword.lower() in lower for keyword in keywords)


def assign_inside_crz(zone: str) -> tuple[int, str]:
    if contains_any(
        zone,
        (
            "Battery",
            "Financial District",
            "World Trade",
            "Chinatown",
            "Little Italy",
            "NoLiTa",
            "Lower East Side",
            "Two Bridges",
            "Seaport",
            "TriBeCa",
            "Hudson Sq",
        ),
    ):
        return 1, "borough_zone_name_crz_lower"
    if contains_any(
        zone,
        (
            "Clinton",
            "Chelsea",
            "Garment",
            "Penn Station",
            "Times Sq",
            "Theater District",
            "Midtown Center",
            "Flatiron",
            "West Chelsea",
        ),
    ):
        return 2, "borough_zone_name_crz_midtown_west"
    if contains_any(
        zone,
        (
            "Gramercy",
            "Kips Bay",
            "Murray Hill",
            "Midtown East",
            "Sutton",
            "Turtle Bay",
            "UN/Turtle Bay",
            "East Village",
            "Alphabet City",
        ),
    ):
        return 3, "borough_zone_name_crz_midtown_east"
    return 4, "borough_zone_name_crz_other"


def assign_manhattan_outside(zone: str) -> tuple[int, str]:
    if contains_any(
        zone,
        (
            "Governor",
            "Marble Hill",
            "Roosevelt Island",
            "Randalls Island",
            "Meatpacking",
        ),
    ):
        return 5, "borough_zone_name_manhattan_outside_south"
    if contains_any(
        zone,
        (
            "Upper East",
            "Upper West",
            "Yorkville",
            "Lenox Hill",
            "Lincoln Square",
            "Central Park",
            "Manhattan Valley",
        ),
    ):
        return 6, "borough_zone_name_manhattan_outside_central"
    return 7, "borough_zone_name_manhattan_outside_north"


def assign_brooklyn(zone: str) -> tuple[int, str]:
    if contains_any(
        zone,
        (
            "Williamsburg",
            "Greenpoint",
            "Bushwick",
            "Bedford",
            "Clinton Hill",
            "Fort Greene",
            "DUMBO",
            "Brooklyn Navy Yard",
        ),
    ):
        return 8, "borough_zone_name_brooklyn_north"
    if contains_any(
        zone,
        (
            "Brooklyn Heights",
            "Park Slope",
            "Carroll Gardens",
            "Cobble Hill",
            "Red Hook",
            "Sunset Park",
            "Windsor Terrace",
            "Gowanus",
            "Boerum Hill",
        ),
    ):
        return 9, "borough_zone_name_brooklyn_west"
    if contains_any(
        zone,
        (
            "Crown Heights",
            "Prospect",
            "Flatbush",
            "Kensington",
            "Borough Park",
            "East Flatbush",
            "Midwood",
            "Ditmas",
        ),
    ):
        return 10, "borough_zone_name_brooklyn_central"
    return 11, "borough_zone_name_brooklyn_south_east"


def assign_queens(zone: str, location_id: int) -> tuple[int, str]:
    if location_id in {132, 138} or contains_any(
        zone, ("JFK", "LaGuardia", "Airport")
    ):
        return 15, "borough_zone_name_queens_airport"
    if contains_any(
        zone,
        (
            "Astoria",
            "Long Island City",
            "Sunnyside",
            "Woodside",
            "Jackson Heights",
            "Elmhurst",
            "Corona",
            "Maspeth",
            "Ridgewood",
        ),
    ):
        return 12, "borough_zone_name_queens_west"
    if contains_any(
        zone,
        (
            "Flushing",
            "Forest Hills",
            "Rego Park",
            "Kew Gardens",
            "Fresh Meadows",
            "Briarwood",
            "Jamaica",
            "Queensboro Hill",
            "Hillcrest",
        ),
    ):
        return 13, "borough_zone_name_queens_central"
    return 14, "borough_zone_name_queens_east"


def assign_bronx(zone: str) -> tuple[int, str]:
    if contains_any(
        zone,
        (
            "Riverdale",
            "Kingsbridge",
            "Van Cortlandt",
            "Spuyten Duyvil",
            "Highbridge",
            "Morris Heights",
            "University Heights",
            "Fordham",
            "West Concourse",
        ),
    ):
        return 16, "borough_zone_name_bronx_west"
    if contains_any(
        zone,
        (
            "Morrisania",
            "Melrose",
            "Mott Haven",
            "Concourse",
            "Crotona",
            "Tremont",
            "Claremont",
            "Bedford Park",
            "Soundview",
        ),
    ):
        return 17, "borough_zone_name_bronx_central"
    return 18, "borough_zone_name_bronx_east"


def build_zone_mapping(output_dir: Path) -> pd.DataFrame:
    lookup = load_lookup()
    rows = []
    crz_set = set(int(x) for x in ct.CRZ_LOCATION_IDS)
    for row in lookup.itertuples(index=False):
        location_id = int(row.LocationID)
        borough = "" if pd.isna(row.Borough) else str(row.Borough)
        zone = "" if pd.isna(row.Zone) else str(row.Zone)
        is_inside = location_id in crz_set
        if is_inside:
            group_id, method = assign_inside_crz(zone)
        elif borough == "Manhattan":
            group_id, method = assign_manhattan_outside(zone)
        elif borough == "Brooklyn":
            group_id, method = assign_brooklyn(zone)
        elif borough == "Queens":
            group_id, method = assign_queens(zone, location_id)
        elif borough == "Bronx":
            group_id, method = assign_bronx(zone)
        elif borough == "Staten Island":
            group_id, method = 19, "borough_staten_island"
        else:
            group_id, method = 20, "borough_unknown_ewr_other"
        rows.append(
            {
                "LocationID": location_id,
                "zone_name": zone,
                "borough": borough,
                "crz_label": "inside_crz" if is_inside else "outside_crz",
                "aggregated_group_id": group_id,
                "aggregated_group_name": GROUP_NAMES[group_id],
                "assignment_method": method,
                "is_inside_crz": bool(is_inside),
            }
        )
    mapping = pd.DataFrame(rows)
    mapping.to_csv(output_dir / "zone_to_20group_mapping.csv", index=False)
    validation = (
        mapping.groupby(["aggregated_group_id", "aggregated_group_name"])["is_inside_crz"]
        .nunique()
        .reset_index(name="unique_crz_status_count")
    )
    validation["mixes_inside_and_outside_crz"] = validation["unique_crz_status_count"] > 1
    validation.to_csv(output_dir / "zone_to_20group_validation.csv", index=False)
    return mapping


def load_yellow_month(path: Path) -> tuple[pd.DataFrame, int]:
    df = pd.read_parquet(path, columns=ct.REQUIRED_COLUMNS)
    return df, len(df)


def construct_original_and_aggregated_month(
    month: str,
    df: pd.DataFrame,
    raw_rows: int,
    location_to_group: np.ndarray,
) -> tuple[ct.SparseTensor, np.ndarray, dict]:
    original = ct.construct_month_sparse(month, df, raw_rows)
    clean = df.copy()
    clean["pickup_datetime"] = pd.to_datetime(clean["tpep_pickup_datetime"], errors="coerce")
    clean["PULocationID"] = pd.to_numeric(clean["PULocationID"], errors="coerce")
    clean["DOLocationID"] = pd.to_numeric(clean["DOLocationID"], errors="coerce")
    clean = clean.dropna(subset=["pickup_datetime", "PULocationID", "DOLocationID"])
    start = ct.MONTH_STARTS[month]
    end = start + pd.Timedelta(hours=ct.MONTH_HOURS[month])
    clean = clean[(clean["pickup_datetime"] >= start) & (clean["pickup_datetime"] < end)].copy()
    clean["PULocationID"] = clean["PULocationID"].astype(int)
    clean["DOLocationID"] = clean["DOLocationID"].astype(int)
    clean = clean[
        clean["PULocationID"].between(1, ct.N_ZONES)
        & clean["DOLocationID"].between(1, ct.N_ZONES)
    ].copy()
    clean["time_index"] = (
        (clean["pickup_datetime"] - ct.TENSOR_START).dt.total_seconds() // 3600
    ).astype(np.int64)
    clean = clean[clean["time_index"].between(0, ct.N_TIME - 1)].copy()
    pickup_group = location_to_group[clean["PULocationID"].to_numpy(np.int64)] - 1
    dropoff_group = location_to_group[clean["DOLocationID"].to_numpy(np.int64)] - 1
    time_index = clean["time_index"].to_numpy(np.int64)
    flat = (pickup_group * N_GROUPS + dropoff_group) * ct.N_TIME + time_index
    counts = np.bincount(flat, minlength=N_GROUPS * N_GROUPS * ct.N_TIME).astype(np.float32)
    tensor = counts.reshape(AGG_SHAPE)
    diagnostics = {
        "month": month,
        "raw_rows": raw_rows,
        "valid_rows": len(clean),
        "dropped_rows": raw_rows - len(clean),
        "tensor_total": float(tensor.sum(dtype=np.float64)),
        "nonzero_entries": int(np.count_nonzero(tensor)),
    }
    return original, tensor, diagnostics


def build_training_sparse(aggregated_tensor: np.ndarray) -> AggregatedSparse:
    train_tensor = aggregated_tensor[:, :, ct.TRAINING_TIME]
    pickup, dropoff, time_local = np.nonzero(train_tensor)
    values = train_tensor[pickup, dropoff, time_local].astype(np.float32)
    positive = values[values > 0]
    scale = float(np.percentile(positive, 99)) if positive.size else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return AggregatedSparse(
        pickup=pickup.astype(np.int64),
        dropoff=dropoff.astype(np.int64),
        time_index=ct.TRAINING_TIME[time_local].astype(np.int64),
        values=(values / scale).astype(np.float32),
        shape=AGG_SHAPE,
        value_scale=scale,
    )


def sparse_prediction(
    pickup: np.ndarray,
    dropoff: np.ndarray,
    time_index: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    pred = np.zeros(len(pickup), dtype=np.float64)
    for r in range(A.shape[1]):
        pred += A[pickup, r] * B[dropoff, r] * C[time_index, r]
    return pred * scale


def mttkrp_from_weights(
    train: AggregatedSparse,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    mode: int,
    weights: np.ndarray,
) -> np.ndarray:
    rank = A.shape[1]
    values = weights.astype(np.float64)
    i, j, k = train.pickup, train.dropoff, train.time_index
    result = np.zeros((train.shape[mode], rank), dtype=np.float64)
    if mode == 0:
        for r in range(rank):
            result[:, r] = np.bincount(i, weights=values * B[j, r] * C[k, r], minlength=train.shape[0])
    elif mode == 1:
        for r in range(rank):
            result[:, r] = np.bincount(j, weights=values * A[i, r] * C[k, r], minlength=train.shape[1])
    elif mode == 2:
        for r in range(rank):
            result[:, r] = np.bincount(k, weights=values * A[i, r] * B[j, r], minlength=train.shape[2])
    else:
        raise ValueError(mode)
    return result.astype(np.float32)


def normalize_cp(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eps = 1e-10
    for r in range(A.shape[1]):
        a_norm = max(float(np.linalg.norm(A[:, r])), eps)
        b_norm = max(float(np.linalg.norm(B[:, r])), eps)
        c_norm = max(float(np.linalg.norm(C[ct.TRAINING_TIME, r])), eps)
        target = (a_norm * b_norm * c_norm) ** (1.0 / 3.0)
        A[:, r] *= target / a_norm
        B[:, r] *= target / b_norm
        C[:, r] *= target / c_norm
    return A, B, C


def same_hour_of_week_forecast(C: np.ndarray) -> np.ndarray:
    forecast = C.astype(np.float64).copy()
    timestamps = pd.date_range(ct.TENSOR_START, periods=ct.N_TIME, freq="h")
    train_ts = timestamps[: ct.POLICY_START_INDEX]
    train_codes = train_ts.dayofweek.to_numpy() * 24 + train_ts.hour.to_numpy()
    global_mean = np.maximum(forecast[: ct.POLICY_START_INDEX].mean(axis=0), 1e-8)
    for t in ct.FEBRUARY_TIME:
        code = timestamps[t].dayofweek * 24 + timestamps[t].hour
        matches = np.flatnonzero(train_codes == code)
        forecast[t] = np.maximum(forecast[matches].mean(axis=0), 1e-8) if matches.size else global_mean
    return forecast.astype(C.dtype, copy=False)


def fit_aggregated_cp(train: AggregatedSparse, rank: int, iterations: int, seed: int) -> AggregatedModel:
    rng = np.random.default_rng(seed + rank)
    A = rng.random((N_GROUPS, rank), dtype=np.float32) + 0.05
    B = rng.random((N_GROUPS, rank), dtype=np.float32) + 0.05
    C = rng.random((ct.N_TIME, rank), dtype=np.float32) + 0.05
    A, B, C = normalize_cp(A, B, C)
    eps = 1e-8
    outer_history: list[dict] = []
    inner_history: list[dict] = []
    factor_time = {"pickup": 0.0, "dropoff": 0.0, "time": 0.0}
    factor_count = {"pickup": 0, "dropoff": 0, "time": 0}

    def loss() -> float:
        pred = sparse_prediction(train.pickup, train.dropoff, train.time_index, A, B, C)
        residual = train.values.astype(np.float64) - pred
        return 0.5 * float(np.dot(residual, residual))

    initial = loss()

    def payload(iteration: int, objective: float, elapsed: float) -> dict:
        return {
            "rank": rank,
            "iteration": iteration,
            "objective": objective,
            "reconstruction_loss": objective,
            "objective_reduction_pct": ct.safe_pct(initial - objective, initial),
            "iteration_time_seconds": elapsed,
        }

    outer_history.append(payload(0, initial, 0.0))
    final = initial
    start = time.perf_counter()
    for iteration in range(1, iterations + 1):
        outer_start = time.perf_counter()
        global_offset = (iteration - 1) * 3
        for step, mode, name in ((1, 0, "pickup"), (2, 1, "dropoff"), (3, 2, "time")):
            update_start = time.perf_counter()
            pred = sparse_prediction(train.pickup, train.dropoff, train.time_index, A, B, C)
            numerator = mttkrp_from_weights(train, A, B, C, mode, train.values)
            denominator = mttkrp_from_weights(train, A, B, C, mode, pred) + eps
            if mode == 0:
                A *= numerator / denominator
                A = np.maximum(A, eps)
            elif mode == 1:
                B *= numerator / denominator
                B = np.maximum(B, eps)
            else:
                ratio = numerator / denominator
                C[ct.TRAINING_TIME] *= ratio[ct.TRAINING_TIME]
                C = np.maximum(C, eps)
                A, B, C = normalize_cp(A, B, C)
            elapsed = time.perf_counter() - update_start
            factor_time[name] += elapsed
            factor_count[name] += 1
            current = loss()
            inner_history.append(
                {
                    "rank": rank,
                    "outer_iteration": iteration,
                    "factor_update_step": step,
                    "global_inner_step": global_offset + step,
                    "factor": name,
                    "objective": current,
                    "reconstruction_loss": current,
                    "objective_reduction_pct": ct.safe_pct(initial - current, initial),
                    "update_time_seconds": elapsed,
                }
            )
            final = current
        outer_history.append(payload(iteration, final, time.perf_counter() - outer_start))
    total_runtime = time.perf_counter() - start
    total_inner = sum(factor_time.values())
    updates = sum(factor_count.values())
    C = same_hour_of_week_forecast(C)
    return AggregatedModel(
        pickup=A,
        dropoff=B,
        time_factor=C,
        outer_history=outer_history,
        inner_history=inner_history,
        initial_objective=initial,
        final_objective=final,
        objective_reduction_pct=ct.safe_pct(initial - final, initial),
        runtime={
            "total_training_time_seconds": total_runtime,
            "total_outer_loop_runtime_seconds": sum(
                row["iteration_time_seconds"] for row in outer_history if row["iteration"] > 0
            ),
            "average_outer_loop_runtime_seconds": sum(
                row["iteration_time_seconds"] for row in outer_history if row["iteration"] > 0
            )
            / iterations,
            "total_inner_loop_runtime_seconds": total_inner,
            "average_inner_loop_runtime_seconds": total_inner / updates,
            "inner_loop_factor_updates": updates,
        },
    )


def predicted_total(model: AggregatedModel, time_indices: np.ndarray, scale: float) -> float:
    weights = (
        model.pickup.sum(axis=0)
        * model.dropoff.sum(axis=0)
        * model.time_factor[time_indices].sum(axis=0)
    )
    return float(weights.sum() * scale)


def plot_loss(model: AggregatedModel, output_dir: Path) -> None:
    trace = pd.DataFrame(model.outer_history)
    trace.to_csv(output_dir / "tensor_completion_loss_trace_20zone.csv", index=False)
    pd.DataFrame(model.inner_history).to_csv(output_dir / "inner_loop_trace_20zone.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = trace[trace["iteration"] > 0]
    ax.plot(plotted["iteration"], plotted["objective"], linewidth=1.8)
    ax.set_title("20-Zone Tensor Completion Loss")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Tensor completion / reconstruction objective")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "tensor_completion_loss_20zone.png", dpi=200)
    plt.close(fig)


def plot_sparsity(summary: pd.DataFrame, output_dir: Path) -> None:
    labels = ["Original 265-zone", "Aggregated 20-zone"]
    values = [
        float(summary["original_sparsity_ratio"].iloc[0]),
        float(summary["aggregated_sparsity_ratio"].iloc[0]),
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, values, color=["#4c78a8", "#f58518"])
    ax.set_title("Original vs 20-Zone Tensor Sparsity")
    ax.set_ylabel("Sparsity ratio")
    ax.set_ylim(0, 1)
    ax.grid(True, axis="y", alpha=0.3)
    for idx, value in enumerate(values):
        ax.text(idx, value, f"{value:.4f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_dir / "original_vs_20zone_sparsity.png", dpi=200)
    plt.close(fig)


def main() -> None:
    full_start = time.perf_counter()
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    mapping = build_zone_mapping(output_dir)
    mixed_groups = bool(
        mapping.groupby("aggregated_group_id")["is_inside_crz"].nunique().gt(1).any()
    )
    if mixed_groups:
        raise RuntimeError("At least one aggregated group mixes CRZ and non-CRZ zones.")
    location_to_group = np.zeros(ct.N_ZONES + 1, dtype=np.int64)
    for row in mapping.itertuples(index=False):
        location_to_group[int(row.LocationID)] = int(row.aggregated_group_id)

    paths = ct.resolve_parquet_paths(args.data_dir)
    raw_months = {month: load_yellow_month(paths[month]) for month in ["2024-12", "2025-01", "2025-02"]}
    original_parts = []
    month_tensors = []
    month_diagnostics = []
    for month in ["2024-12", "2025-01", "2025-02"]:
        original, aggregate, diagnostics = construct_original_and_aggregated_month(
            month, raw_months[month][0], raw_months[month][1], location_to_group
        )
        original_parts.append(original)
        month_tensors.append(aggregate)
        month_diagnostics.append(diagnostics)
    original_sparse = ct.concatenate_sparse(original_parts)
    aggregated_tensor = np.sum(np.stack(month_tensors, axis=0), axis=0).astype(np.float32)
    pd.DataFrame(month_diagnostics).to_csv(output_dir / "aggregated_20zone_monthly_summary.csv", index=False)
    np.savez_compressed(
        output_dir / "aggregated_20zone_tensor.npz",
        tensor=aggregated_tensor,
        tensor_shape=np.asarray(AGG_SHAPE, dtype=np.int64),
        group_ids=np.arange(1, N_GROUPS + 1, dtype=np.int64),
        group_names=np.asarray([GROUP_NAMES[i] for i in range(1, N_GROUPS + 1)]),
        time_start=str(ct.TENSOR_START),
        time_end_exclusive=str(ct.TENSOR_END_EXCLUSIVE),
    )

    original_entries = int(np.prod(ct.TENSOR_SHAPE))
    aggregated_entries = int(np.prod(AGG_SHAPE))
    original_nnz = original_sparse.nnz
    aggregated_nnz = int(np.count_nonzero(aggregated_tensor))
    original_sparsity = 1.0 - original_nnz / float(original_entries)
    aggregated_sparsity = 1.0 - aggregated_nnz / float(aggregated_entries)
    original_avg = original_sparse.total_trips / original_nnz
    aggregated_total = float(aggregated_tensor.sum(dtype=np.float64))
    aggregated_avg = aggregated_total / aggregated_nnz
    sparsity_improvement = original_sparsity - aggregated_sparsity
    sparsity_summary = pd.DataFrame(
        [
            {
                "original_tensor_shape": str(ct.TENSOR_SHAPE),
                "aggregated_tensor_shape": str(AGG_SHAPE),
                "original_total_entries": original_entries,
                "aggregated_total_entries": aggregated_entries,
                "original_nonzero_entries": original_nnz,
                "aggregated_nonzero_entries": aggregated_nnz,
                "original_sparsity_ratio": original_sparsity,
                "aggregated_sparsity_ratio": aggregated_sparsity,
                "original_average_trips_per_nonzero_entry": original_avg,
                "aggregated_average_trips_per_nonzero_entry": aggregated_avg,
                "sparsity_improvement": sparsity_improvement,
                "sparsity_improvement_percent_of_original": ct.safe_pct(
                    sparsity_improvement, original_sparsity
                ),
            }
        ]
    )
    sparsity_summary.to_csv(output_dir / "aggregation_sparsity_summary.csv", index=False)
    plot_sparsity(sparsity_summary, output_dir)

    train = build_training_sparse(aggregated_tensor)
    model = fit_aggregated_cp(train, args.rank, args.iterations, args.seed)
    plot_loss(model, output_dir)
    pd.DataFrame([model.runtime]).to_csv(output_dir / "runtime_20zone_rank12.csv", index=False)
    predicted_feb = predicted_total(model, ct.FEBRUARY_TIME, train.value_scale)
    observed_feb = float(aggregated_tensor[:, :, ct.FEBRUARY_TIME].sum(dtype=np.float64))
    difference = predicted_feb - observed_feb
    result = pd.DataFrame(
        [
            {
                "aggregation_method_used": "borough_zone_name_assignment_with_existing_crz_mapping",
                "number_of_final_groups": N_GROUPS,
                "any_group_mixes_crz_and_non_crz_zones": mixed_groups,
                "aggregated_tensor_shape": str(AGG_SHAPE),
                "rank": args.rank,
                "outer_loop_iterations": args.iterations,
                "inner_loop_factor_updates": model.runtime["inner_loop_factor_updates"],
                "original_sparsity_ratio": original_sparsity,
                "aggregated_sparsity_ratio": aggregated_sparsity,
                "sparsity_improvement": sparsity_improvement,
                "predicted_february_without_congestion_pricing": predicted_feb,
                "observed_february_with_congestion_pricing": observed_feb,
                "difference_predicted_minus_observed": difference,
                "percent_difference": ct.safe_pct(difference, observed_feb),
                "initial_objective": model.initial_objective,
                "final_objective": model.final_objective,
                "objective_reduction_percent": model.objective_reduction_pct,
                "tensor_completion_loss_graph": str(output_dir / "tensor_completion_loss_20zone.png"),
                "sparsity_comparison_graph": str(output_dir / "original_vs_20zone_sparsity.png"),
                "full_script_runtime_seconds": time.perf_counter() - full_start,
            }
        ]
    )
    result.to_csv(output_dir / "aggregated_20zone_final_result.csv", index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:,.6f}"))


if __name__ == "__main__":
    main()
