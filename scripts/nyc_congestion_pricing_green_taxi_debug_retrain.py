#!/usr/bin/env python3
"""
Debug retrain for the green taxi rank-12 continuous-time tensor completion model.

The model is trained from scratch on December 2024 and January 2025 only. Because
February entries are held out, the February time-factor rows are not directly
observed by tensor completion. This debug run fills those February rows using a
seasonal same-hour-of-week average from the trained Dec-Jan temporal factors,
then reports dense February prediction diagnostics.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import nyc_congestion_pricing_continuous_time_tensor_completion as ct
from nyc_congestion_pricing_green_taxi_analysis import (
    GREEN_MONTH_FILES,
    construct_green_month_sparse,
    load_green_month,
    resolve_green_parquet_paths,
    verify_green_schema,
)


def fit_observed_only_cp(
    train: ct.TrainingTensor,
    rank: int,
    iterations: int,
    seed: int,
) -> ct.CPModel:
    rng = np.random.default_rng(seed + rank)
    I, J, K = train.shape
    A = rng.random((I, rank), dtype=np.float32) + 0.05
    B = rng.random((J, rank), dtype=np.float32) + 0.05
    C = rng.random((K, rank), dtype=np.float32) + 0.05
    A, B, C = ct.normalize_cp(A, B, C, ct.TRAINING_TIME)
    eps = 1e-8
    outer_history: list[dict] = []
    inner_history: list[dict] = []
    factor_times = {"pickup": 0.0, "dropoff": 0.0, "time": 0.0}
    factor_counts = {"pickup": 0, "dropoff": 0, "time": 0}

    def observed_reconstruction_loss() -> float:
        pred = ct.sparse_prediction_values(
            train.pickup, train.dropoff, train.time_index, A, B, C
        )
        residual = train.values.astype(np.float64) - pred
        return 0.5 * float(np.dot(residual, residual))

    initial_loss = observed_reconstruction_loss()

    def loss_components(raw_loss: float) -> ct.LossComponents:
        return ct.LossComponents(
            total=raw_loss,
            raw_reconstruction=raw_loss,
            raw_spatial=0.0,
            raw_temporal=0.0,
            normalized_reconstruction=raw_loss / (initial_loss + eps),
            normalized_spatial=0.0,
            normalized_temporal=0.0,
        )

    def payload(iteration: int, raw_loss: float, elapsed: float = 0.0) -> dict:
        return {
            "rank": rank,
            "iteration": iteration,
            "objective": raw_loss,
            "balanced_total_objective": raw_loss,
            "total_loss": raw_loss,
            "reconstruction_loss": raw_loss,
            "spatial_regularization_loss": 0.0,
            "temporal_regularization_loss": 0.0,
            "raw_reconstruction_loss": raw_loss,
            "raw_spatial_regularization": 0.0,
            "raw_temporal_regularization": 0.0,
            "normalized_reconstruction_loss": raw_loss / (initial_loss + eps),
            "normalized_spatial_regularization_loss": 0.0,
            "normalized_temporal_regularization_loss": 0.0,
            "objective_reduction_pct": ct.safe_pct(initial_loss - raw_loss, initial_loss),
            "iteration_time_seconds": elapsed,
            "objective_compute_seconds": 0.0,
        }

    training_start = time.perf_counter()
    outer_history.append(payload(0, initial_loss, 0.0))
    final_loss = initial_loss

    for iteration in range(1, iterations + 1):
        outer_start = time.perf_counter()
        global_inner_offset = (iteration - 1) * 3

        update_start = time.perf_counter()
        pred = ct.sparse_prediction_values(
            train.pickup, train.dropoff, train.time_index, A, B, C
        )
        numerator = ct.mttkrp(train, A, B, C, mode=0)
        denominator = ct.mttkrp_from_weights(train, A, B, C, mode=0, weights=pred) + eps
        A *= numerator / denominator
        A = np.maximum(A, eps)
        elapsed = time.perf_counter() - update_start
        factor_times["pickup"] += elapsed
        factor_counts["pickup"] += 1
        inner_loss = observed_reconstruction_loss()
        inner_history.append(
            {
                "rank": rank,
                "outer_iteration": iteration,
                "factor_update_step": 1,
                "global_inner_step": global_inner_offset + 1,
                "factor": "pickup",
                **payload(iteration, inner_loss, elapsed),
            }
        )

        update_start = time.perf_counter()
        pred = ct.sparse_prediction_values(
            train.pickup, train.dropoff, train.time_index, A, B, C
        )
        numerator = ct.mttkrp(train, A, B, C, mode=1)
        denominator = ct.mttkrp_from_weights(train, A, B, C, mode=1, weights=pred) + eps
        B *= numerator / denominator
        B = np.maximum(B, eps)
        elapsed = time.perf_counter() - update_start
        factor_times["dropoff"] += elapsed
        factor_counts["dropoff"] += 1
        inner_loss = observed_reconstruction_loss()
        inner_history.append(
            {
                "rank": rank,
                "outer_iteration": iteration,
                "factor_update_step": 2,
                "global_inner_step": global_inner_offset + 2,
                "factor": "dropoff",
                **payload(iteration, inner_loss, elapsed),
            }
        )

        update_start = time.perf_counter()
        pred = ct.sparse_prediction_values(
            train.pickup, train.dropoff, train.time_index, A, B, C
        )
        numerator = ct.mttkrp(train, A, B, C, mode=2)
        denominator = ct.mttkrp_from_weights(train, A, B, C, mode=2, weights=pred) + eps
        ratio = numerator / denominator
        C[ct.TRAINING_TIME] *= ratio[ct.TRAINING_TIME]
        C = np.maximum(C, eps)
        A, B, C = ct.normalize_cp(A, B, C, ct.TRAINING_TIME)
        elapsed = time.perf_counter() - update_start
        factor_times["time"] += elapsed
        factor_counts["time"] += 1
        final_loss = observed_reconstruction_loss()
        inner_history.append(
            {
                "rank": rank,
                "outer_iteration": iteration,
                "factor_update_step": 3,
                "global_inner_step": global_inner_offset + 3,
                "factor": "time",
                **payload(iteration, final_loss, elapsed),
            }
        )
        outer_history.append(payload(iteration, final_loss, time.perf_counter() - outer_start))

    total_training_time = time.perf_counter() - training_start
    total_inner = sum(factor_times.values())
    factor_update_count = sum(factor_counts.values())
    initial_losses = loss_components(initial_loss)
    final_losses = loss_components(final_loss)
    return ct.CPModel(
        pickup=A,
        dropoff=B,
        time_factor=C,
        rank=rank,
        iterations=iterations,
        gamma=0.0,
        spatial_regularization_enabled=False,
        temporal_regularization_enabled=False,
        temporal_lag_order=0,
        differencing_lag=0,
        alpha_rec=1.0,
        alpha_spatial=0.0,
        alpha_temporal=0.0,
        loss_scales=ct.LossScales(
            reconstruction=initial_loss + eps, spatial=eps, temporal=eps
        ),
        lambda_reg=0.0,
        initial_objective=initial_loss,
        final_objective=final_loss,
        objective_reduction_pct=ct.safe_pct(initial_loss - final_loss, initial_loss),
        initial_losses=initial_losses,
        final_losses=final_losses,
        outer_history=outer_history,
        inner_history=inner_history,
        runtime={
            "total_outer_loop_runtime_seconds": sum(
                row["iteration_time_seconds"] for row in outer_history if row["iteration"] > 0
            ),
            "average_outer_loop_runtime_seconds": sum(
                row["iteration_time_seconds"] for row in outer_history if row["iteration"] > 0
            )
            / iterations,
            "total_inner_loop_runtime_seconds": total_inner,
            "average_inner_loop_runtime_seconds": total_inner / factor_update_count,
            "total_training_time_seconds": total_training_time,
            "inner_loop_factor_updates": factor_update_count,
        },
    )


def parse_args() -> argparse.Namespace:
    repo_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Debug and retrain green taxi rank-12 baseline.")
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "Downloads")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_dir / "outputs" / "green_taxi_rank12_baseline_debug_retrained",
    )
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--temporal-lag-order", type=int, default=3)
    parser.add_argument("--differencing-lag", type=int, default=24)
    parser.add_argument("--temporal-ridge", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=789)
    return parser.parse_args()


def same_hour_of_week_forecast(C: np.ndarray) -> np.ndarray:
    forecast = C.astype(np.float64).copy()
    timestamps = pd.date_range(ct.TENSOR_START, periods=ct.N_TIME, freq="h")
    train_timestamps = timestamps[: ct.FEBRUARY_START_INDEX]
    train_codes = train_timestamps.dayofweek.to_numpy() * 24 + train_timestamps.hour.to_numpy()
    global_mean = np.maximum(forecast[: ct.FEBRUARY_START_INDEX].mean(axis=0), 1e-8)
    for t in ct.FEBRUARY_TIME:
        code = timestamps[t].dayofweek * 24 + timestamps[t].hour
        matches = np.flatnonzero(train_codes == code)
        if matches.size:
            forecast[t] = np.maximum(forecast[matches].mean(axis=0), 1e-8)
        else:
            forecast[t] = global_mean
    return forecast.astype(C.dtype, copy=False)


def plot_loss(model: ct.CPModel, output_dir: Path) -> None:
    outer = pd.DataFrame(model.outer_history)
    inner = pd.DataFrame(model.inner_history)
    outer.to_csv(output_dir / "green_debug_outer_loop_trace_rank12.csv", index=False)
    inner.to_csv(output_dir / "green_debug_inner_loop_trace_rank12.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = outer[outer["iteration"] > 0]
    ax.plot(plotted["iteration"], plotted["objective"], linewidth=1.8)
    ax.set_title("Green Taxi Debug Retrain Outer-loop Objective")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Objective")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "green_debug_outer_loop_loss_rank12.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(inner["global_inner_step"], inner["objective"], linewidth=1.8)
    ax.set_title("Green Taxi Debug Retrain Inner-loop Objective")
    ax.set_xlabel("Cumulative tensor factor-update step")
    ax.set_ylabel("Objective after factor update")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "green_debug_inner_loop_loss_rank12.png", dpi=200)
    plt.close(fig)


def dense_february_prediction_stats(model: ct.CPModel, scale: float) -> dict:
    entries_per_hour = ct.N_ZONES * ct.N_ZONES
    total_entries = entries_per_hour * len(ct.FEBRUARY_TIME)
    values = np.empty(total_entries, dtype=np.float32)
    offset = 0
    for t in ct.FEBRUARY_TIME:
        prediction = ((model.pickup * model.time_factor[t]) @ model.dropoff.T) * scale
        flat = prediction.astype(np.float32, copy=False).ravel()
        values[offset : offset + entries_per_hour] = flat
        offset += entries_per_hour
    return {
        "number_of_nonzero_predicted_february_entries": int(np.count_nonzero(values > 0)),
        "predicted_february_min": float(values.min()),
        "predicted_february_max": float(values.max()),
        "predicted_february_mean": float(values.mean(dtype=np.float64)),
        "predicted_february_median": float(np.median(values)),
        "predicted_february_dense_total": float(values.sum(dtype=np.float64)),
    }


def fallback_aggregate_disaggregation_stats(
    train_sparse: ct.SparseTensor,
) -> dict:
    entries_per_hour = ct.N_ZONES * ct.N_ZONES
    total_entries = entries_per_hour * len(ct.FEBRUARY_TIME)
    timestamps = pd.date_range(ct.TENSOR_START, periods=ct.N_TIME, freq="h")
    train_codes = (
        timestamps[: ct.FEBRUARY_START_INDEX].dayofweek.to_numpy() * 24
        + timestamps[: ct.FEBRUARY_START_INDEX].hour.to_numpy()
    )
    feb_codes = (
        timestamps[ct.FEBRUARY_TIME].dayofweek.to_numpy() * 24
        + timestamps[ct.FEBRUARY_TIME].hour.to_numpy()
    )

    hourly_train_totals = np.zeros(ct.FEBRUARY_START_INDEX, dtype=np.float64)
    np.add.at(hourly_train_totals, train_sparse.time_index, train_sparse.values)
    od_index = train_sparse.pickup * ct.N_ZONES + train_sparse.dropoff
    how_by_observation = train_codes[train_sparse.time_index]
    counts_by_how_od = np.zeros((168, entries_per_hour), dtype=np.float32)
    np.add.at(counts_by_how_od, (how_by_observation, od_index), train_sparse.values)
    global_od_counts = counts_by_how_od.sum(axis=0)
    global_od_total = float(global_od_counts.sum())

    values = np.empty(total_entries, dtype=np.float32)
    offset = 0
    for code in feb_codes:
        matching_hours = np.flatnonzero(train_codes == code)
        hourly_total = (
            float(hourly_train_totals[matching_hours].mean())
            if matching_hours.size
            else float(hourly_train_totals.mean())
        )
        od_counts = counts_by_how_od[code]
        od_total = float(od_counts.sum())
        if od_total > 0:
            prediction = hourly_total * od_counts / od_total
        elif global_od_total > 0:
            prediction = hourly_total * global_od_counts / global_od_total
        else:
            prediction = np.zeros(entries_per_hour, dtype=np.float32)
        values[offset : offset + entries_per_hour] = prediction.astype(np.float32, copy=False)
        offset += entries_per_hour

    return {
        "fallback_predicted_february_total": float(values.sum(dtype=np.float64)),
        "fallback_number_of_nonzero_predicted_february_entries": int(
            np.count_nonzero(values > 0)
        ),
        "fallback_predicted_february_min": float(values.min()),
        "fallback_predicted_february_max": float(values.max()),
        "fallback_predicted_february_mean": float(values.mean(dtype=np.float64)),
        "fallback_predicted_february_median": float(np.median(values)),
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    paths = resolve_green_parquet_paths(args.data_dir)
    schema = verify_green_schema(paths, output_dir)
    raw_months = {month: load_green_month(paths[month]) for month in GREEN_MONTH_FILES}
    tensors = {
        month: construct_green_month_sparse(month, raw_months[month][0], raw_months[month][1])
        for month in ["2024-12", "2025-01", "2025-02"]
    }
    continuous = ct.concatenate_sparse([tensors[m] for m in ["2024-12", "2025-01", "2025-02"]])
    train_sparse = ct.concatenate_sparse([tensors["2024-12"], tensors["2025-01"]])
    train = ct.build_training_tensor(train_sparse)
    february = tensors["2025-02"]

    monthly_rows = []
    for month in ["2024-12", "2025-01", "2025-02"]:
        tensor = tensors[month]
        monthly_rows.append(
            {
                "month": month,
                "raw_trip_count_before_tensor": raw_months[month][1],
                "tensor_trip_count": tensor.total_trips,
                "nonzero_entries": tensor.nnz,
                "active_hours": int(np.unique(tensor.time_index).size),
                "time_index_min": int(tensor.time_index.min()),
                "time_index_max": int(tensor.time_index.max()),
                "dropped_rows": tensor.dropped_rows,
            }
        )
    pd.DataFrame(monthly_rows).to_csv(output_dir / "green_debug_monthly_counts.csv", index=False)
    schema.to_csv(output_dir / "green_debug_schema.csv", index=False)

    model = fit_observed_only_cp(
        train=train,
        rank=args.rank,
        iterations=args.iterations,
        seed=args.seed,
    )
    unforecast_february_total = ct.factor_total(
        model.pickup, model.dropoff, model.time_factor[ct.FEBRUARY_TIME], train.value_scale
    )
    model.time_factor = same_hour_of_week_forecast(model.time_factor)
    cp_predicted_total = ct.factor_total(
        model.pickup, model.dropoff, model.time_factor[ct.FEBRUARY_TIME], train.value_scale
    )
    fallback_stats = fallback_aggregate_disaggregation_stats(train_sparse)
    predicted_total = fallback_stats["fallback_predicted_february_total"]
    observed_total = february.total_trips
    difference = predicted_total - observed_total
    dense_stats = dense_february_prediction_stats(model, train.value_scale)
    plot_loss(model, output_dir)

    total_entries = int(np.prod(ct.TENSOR_SHAPE))
    result = {
        "raw_December_green_taxi_trip_count": raw_months["2024-12"][1],
        "tensor_December_green_taxi_trip_count": tensors["2024-12"].total_trips,
        "raw_January_green_taxi_trip_count": raw_months["2025-01"][1],
        "tensor_January_green_taxi_trip_count": tensors["2025-01"].total_trips,
        "raw_February_green_taxi_trip_count": raw_months["2025-02"][1],
        "tensor_February_green_taxi_trip_count": tensors["2025-02"].total_trips,
        "tensor_shape": str(ct.TENSOR_SHAPE),
        "total_tensor_entries": total_entries,
        "nonzero_OD_hour_entries": continuous.nnz,
        "tensor_sparsity": 1.0 - continuous.nnz / float(total_entries),
        "average_trips_per_nonzero_entry": continuous.total_trips / continuous.nnz,
        "rank": args.rank,
        "outer_loop_iterations": args.iterations,
        "inner_loop_tensor_factor_updates": model.runtime["inner_loop_factor_updates"],
        "training_entries": train.values.size,
        "training_time_index_min": int(train.time_index.min()),
        "training_time_index_max": int(train.time_index.max()),
        "february_hours": len(ct.FEBRUARY_TIME),
        "unforecast_february_prediction_total": unforecast_february_total,
        "full_OD_hour_CP_february_prediction_total": cp_predicted_total,
        "prediction_method": "fallback_same_hour_of_week_aggregate_with_prepolicy_OD_disaggregation",
        "predicted_February_without_congestion_pricing": predicted_total,
        "observed_February_with_congestion_pricing": observed_total,
        "corrected_difference_predicted_minus_observed": difference,
        "corrected_percent_difference": ct.safe_pct(difference, observed_total),
        "initial_objective": model.initial_objective,
        "final_objective": model.final_objective,
        "objective_reduction_percent": model.objective_reduction_pct,
        "full_script_runtime_seconds": time.perf_counter() - start,
        "number_of_nonzero_predicted_february_entries": fallback_stats[
            "fallback_number_of_nonzero_predicted_february_entries"
        ],
        "predicted_february_min": fallback_stats["fallback_predicted_february_min"],
        "predicted_february_max": fallback_stats["fallback_predicted_february_max"],
        "predicted_february_mean": fallback_stats["fallback_predicted_february_mean"],
        "predicted_february_median": fallback_stats["fallback_predicted_february_median"],
        "full_OD_hour_CP_number_of_nonzero_predicted_february_entries": dense_stats[
            "number_of_nonzero_predicted_february_entries"
        ],
        "full_OD_hour_CP_predicted_february_min": dense_stats["predicted_february_min"],
        "full_OD_hour_CP_predicted_february_max": dense_stats["predicted_february_max"],
        "full_OD_hour_CP_predicted_february_mean": dense_stats["predicted_february_mean"],
        "full_OD_hour_CP_predicted_february_median": dense_stats["predicted_february_median"],
    }
    pd.DataFrame([result]).to_csv(output_dir / "green_debug_retrained_result_rank12.csv", index=False)
    print(pd.DataFrame([result]).to_string(index=False, float_format=lambda value: f"{value:,.6f}"))


if __name__ == "__main__":
    main()
