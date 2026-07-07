#!/usr/bin/env python3
"""
Debug rerun for standard unconstrained ALS vs projected non-negative ALS on the
20-zone aggregated tensor.

This script intentionally does not reuse trained factors or prediction files
from the previous 20-zone runs. It loads only the aggregated tensor data.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR / "scripts"))
sys.path.insert(0, str(SCRIPT_DIR))
os.environ.setdefault(
    "MPLCONFIGDIR", str(REPO_DIR / "sparsity_aggregation" / ".matplotlib_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import nyc_congestion_pricing_continuous_time_tensor_completion as ct
import run_20zone_aggregation_experiment as agg


@dataclass
class ALSModel:
    pickup: np.ndarray
    dropoff: np.ndarray
    time_factor: np.ndarray
    outer_history: list[dict]
    projection_history: list[dict]
    initial_objective: float
    final_objective: float
    objective_reduction_pct: float
    runtime: dict
    constrained: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug rerun standard vs NTC 20-zone ALS.")
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20240625)
    parser.add_argument("--ridge", type=float, default=1e-5)
    parser.add_argument(
        "--aggregated-dir",
        type=Path,
        default=REPO_DIR / "sparsity_aggregation" / "outputs" / "aggregated_20zone_tensor",
    )
    parser.add_argument(
        "--standard-output-dir",
        type=Path,
        default=REPO_DIR
        / "sparsity_aggregation"
        / "outputs"
        / "20zone_standard_tensor_completion_rerun_debug",
    )
    parser.add_argument(
        "--ntc-output-dir",
        type=Path,
        default=REPO_DIR
        / "sparsity_aggregation"
        / "outputs"
        / "20zone_nonnegative_tensor_completion_rerun_debug",
    )
    return parser.parse_args()


def load_tensor(aggregated_dir: Path) -> np.ndarray:
    tensor_path = aggregated_dir / "aggregated_20zone_tensor.npz"
    if not tensor_path.exists():
        raise FileNotFoundError(
            f"Missing {tensor_path}. Run run_20zone_aggregation_experiment.py first."
        )
    with np.load(tensor_path, allow_pickle=True) as data:
        tensor = data["tensor"].astype(np.float64)
    if tensor.shape != agg.AGG_SHAPE:
        raise ValueError(f"Expected {agg.AGG_SHAPE}, got {tensor.shape}")
    return tensor


def build_train(tensor: np.ndarray) -> agg.AggregatedSparse:
    return agg.build_training_sparse(tensor.astype(np.float32))


def observed_prediction(train: agg.AggregatedSparse, W: np.ndarray, V: np.ndarray, X: np.ndarray) -> np.ndarray:
    pred = np.zeros(len(train.values), dtype=np.float64)
    for r in range(W.shape[1]):
        pred += W[train.pickup, r] * V[train.dropoff, r] * X[train.time_index, r]
    return pred


def objective(train: agg.AggregatedSparse, W: np.ndarray, V: np.ndarray, X: np.ndarray) -> float:
    residual = train.values.astype(np.float64) - observed_prediction(train, W, V, X)
    return 0.5 * float(np.dot(residual, residual))


def solve_rows(
    n_rows: int,
    row_groups: list[np.ndarray],
    design_left: np.ndarray,
    design_right: np.ndarray,
    values: np.ndarray,
    rank: int,
    ridge: float,
) -> np.ndarray:
    updated = np.zeros((n_rows, rank), dtype=np.float64)
    eye = np.eye(rank, dtype=np.float64)
    for row in range(n_rows):
        idx = row_groups[row]
        if idx.size == 0:
            continue
        design = design_left[idx] * design_right[idx]
        target = values[idx].astype(np.float64)
        lhs = design.T @ design + ridge * eye
        rhs = design.T @ target
        updated[row] = np.linalg.solve(lhs, rhs)
    return updated


def make_row_groups(row_index: np.ndarray, n_rows: int) -> list[np.ndarray]:
    order = np.argsort(row_index, kind="mergesort")
    sorted_rows = row_index[order]
    groups: list[np.ndarray] = []
    start = 0
    for row in range(n_rows):
        end = np.searchsorted(sorted_rows, row, side="right")
        groups.append(order[start:end])
        start = end
    return groups


def same_hour_forecast(X: np.ndarray, constrained: bool) -> np.ndarray:
    forecast = X.astype(np.float64).copy()
    timestamps = pd.date_range(ct.TENSOR_START, periods=ct.N_TIME, freq="h")
    train_codes = (
        timestamps[: ct.FEBRUARY_START_INDEX].dayofweek.to_numpy() * 24
        + timestamps[: ct.FEBRUARY_START_INDEX].hour.to_numpy()
    )
    global_mean = forecast[: ct.FEBRUARY_START_INDEX].mean(axis=0)
    for t in ct.FEBRUARY_TIME:
        code = timestamps[t].dayofweek * 24 + timestamps[t].hour
        matches = np.flatnonzero(train_codes == code)
        forecast[t] = forecast[matches].mean(axis=0) if matches.size else global_mean
    if constrained:
        forecast = np.maximum(forecast, 0.0)
    return forecast


def project_factor(
    factor: np.ndarray,
    constrained: bool,
    projection_history: list[dict],
    iteration: int,
    factor_name: str,
    log: bool = True,
) -> np.ndarray:
    negatives = int(np.count_nonzero(factor < 0))
    if log:
        projection_history.append(
            {
                "iteration": iteration,
                "factor": factor_name,
                "negative_entries_before_projection": negatives,
            }
        )
    if constrained:
        return np.maximum(factor, 0.0)
    return factor


def fit_als(
    train: agg.AggregatedSparse,
    rank: int,
    iterations: int,
    seed: int,
    ridge: float,
    constrained: bool,
) -> ALSModel:
    rng = np.random.default_rng(seed)
    W = rng.normal(0.25, 0.10, size=(agg.N_GROUPS, rank))
    V = rng.normal(0.25, 0.10, size=(agg.N_GROUPS, rank))
    X = rng.normal(0.25, 0.10, size=(ct.N_TIME, rank))
    if constrained:
        W = np.maximum(W, 0.0)
        V = np.maximum(V, 0.0)
        X = np.maximum(X, 0.0)

    projection_history: list[dict] = []
    outer_history: list[dict] = []
    factor_times = {"pickup": 0.0, "dropoff": 0.0, "time": 0.0}
    initial = objective(train, W, V, X)
    outer_history.append(
        {
            "iteration": 0,
            "objective": initial,
            "objective_reduction_percent": 0.0,
            "iteration_time_seconds": 0.0,
        }
    )
    start = time.perf_counter()
    final = initial
    factor_steps = {"pickup": 2.5e-2, "dropoff": 2.5e-2, "time": 2.5e-2}

    def gradient(mode: int) -> np.ndarray:
        residual = observed_prediction(train, W, V, X) - train.values.astype(np.float64)
        return agg.mttkrp_from_weights(train, W, V, X, mode, residual).astype(np.float64)

    def update_factor(mode: int, name: str, current_objective: float, iteration: int) -> float:
        nonlocal W, V, X
        step = factor_steps[name]
        grad = gradient(mode)
        grad_scale = max(float(np.linalg.norm(grad)), 1.0)
        scaled_step = step / grad_scale
        if mode == 0:
            W = project_factor(W - scaled_step * grad, constrained, projection_history, iteration, "W")
        elif mode == 1:
            V = project_factor(V - scaled_step * grad, constrained, projection_history, iteration, "V")
        else:
            candidate = X.copy()
            candidate[ct.TRAINING_TIME] = X[ct.TRAINING_TIME] - scaled_step * grad[ct.TRAINING_TIME]
            X = project_factor(candidate, constrained, projection_history, iteration, "X")
        return objective(train, W, V, X)

    for iteration in range(1, iterations + 1):
        outer_start = time.perf_counter()

        step_start = time.perf_counter()
        final = update_factor(0, "pickup", final, iteration)
        factor_times["pickup"] += time.perf_counter() - step_start

        step_start = time.perf_counter()
        final = update_factor(1, "dropoff", final, iteration)
        factor_times["dropoff"] += time.perf_counter() - step_start

        step_start = time.perf_counter()
        final = update_factor(2, "time", final, iteration)
        factor_times["time"] += time.perf_counter() - step_start

        outer_history.append(
            {
                "iteration": iteration,
                "objective": final,
                "objective_reduction_percent": ct.safe_pct(initial - final, initial),
                "iteration_time_seconds": time.perf_counter() - outer_start,
            }
        )

    X = same_hour_forecast(X, constrained)
    if constrained:
        W = np.maximum(W, 0.0)
        V = np.maximum(V, 0.0)
        X = np.maximum(X, 0.0)
    total_runtime = time.perf_counter() - start
    total_inner = sum(factor_times.values())
    updates = iterations * 3
    return ALSModel(
        pickup=W,
        dropoff=V,
        time_factor=X,
        outer_history=outer_history,
        projection_history=projection_history,
        initial_objective=initial,
        final_objective=final,
        objective_reduction_pct=ct.safe_pct(initial - final, initial),
        runtime={
            "total_training_time_seconds": total_runtime,
            "total_inner_loop_runtime_seconds": total_inner,
            "average_inner_loop_runtime_seconds": total_inner / updates,
            "inner_loop_factor_updates": updates,
        },
        constrained=constrained,
    )


def february_prediction(model: ALSModel, scale: float) -> np.ndarray:
    prediction = np.empty((agg.N_GROUPS, agg.N_GROUPS, len(ct.FEBRUARY_TIME)), dtype=np.float64)
    for local_t, t in enumerate(ct.FEBRUARY_TIME):
        prediction[:, :, local_t] = (
            (model.pickup * model.time_factor[t]) @ model.dropoff.T
        ) * scale
    return prediction


def factor_negative_counts(model: ALSModel) -> dict:
    return {
        "final_negative_entries_in_W": int(np.count_nonzero(model.pickup < 0)),
        "final_negative_entries_in_V": int(np.count_nonzero(model.dropoff < 0)),
        "final_negative_entries_in_X": int(np.count_nonzero(model.time_factor < 0)),
    }


def projection_averages(model: ALSModel) -> dict:
    history = pd.DataFrame(model.projection_history)
    rows = {}
    for factor in ("W", "V", "X"):
        subset = history[history["factor"] == factor]
        rows[f"average_negative_entries_in_{factor}_before_projection"] = (
            float(subset["negative_entries_before_projection"].mean()) if len(subset) else 0.0
        )
    return rows


def write_outputs(
    model: ALSModel,
    tensor: np.ndarray,
    train: agg.AggregatedSparse,
    output_dir: Path,
    method: str,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction = february_prediction(model, train.value_scale)
    observed = float(tensor[:, :, ct.FEBRUARY_TIME].sum(dtype=np.float64))
    predicted = float(prediction.sum(dtype=np.float64))
    result = {
        "method": method,
        "tensor_shape": str(agg.AGG_SHAPE),
        "rank": model.pickup.shape[1],
        "outer_loop_iterations": len(model.outer_history) - 1,
        "inner_loop_factor_updates": model.runtime["inner_loop_factor_updates"],
        "initial_objective": model.initial_objective,
        "final_objective": model.final_objective,
        "objective_reduction_percent": model.objective_reduction_pct,
        "predicted_february_without_congestion_pricing": predicted,
        "observed_february_with_congestion_pricing": observed,
        "difference_predicted_minus_observed": predicted - observed,
        "percent_difference": ct.safe_pct(predicted - observed, observed),
        "final_negative_predicted_entries": int(np.count_nonzero(prediction < 0)),
        "minimum_predicted_value": float(prediction.min()),
        "maximum_predicted_value": float(prediction.max()),
        "mean_predicted_value": float(prediction.mean()),
        "median_predicted_value": float(np.median(prediction)),
        **factor_negative_counts(model),
        **projection_averages(model),
    }
    pd.DataFrame(model.outer_history).to_csv(output_dir / "loss_trace.csv", index=False)
    pd.DataFrame(model.projection_history).to_csv(
        output_dir / "projection_debug_trace.csv", index=False
    )
    pd.DataFrame([result]).to_csv(output_dir / "counterfactual_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    trace = pd.DataFrame(model.outer_history)
    ax.plot(trace.loc[trace["iteration"] > 0, "iteration"], trace.loc[trace["iteration"] > 0, "objective"], linewidth=1.8)
    ax.set_title(f"{method} 20-Zone Tensor Completion Loss")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Tensor completion objective")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "loss.png", dpi=200)
    plt.close(fig)
    return result


def main() -> None:
    args = parse_args()
    tensor = load_tensor(args.aggregated_dir.expanduser().resolve())
    train = build_train(tensor)
    standard = fit_als(train, args.rank, args.iterations, args.seed, args.ridge, constrained=False)
    ntc = fit_als(train, args.rank, args.iterations, args.seed, args.ridge, constrained=True)
    standard_result = write_outputs(
        standard,
        tensor,
        train,
        args.standard_output_dir.expanduser().resolve(),
        "standard 20-zone tensor completion rerun",
    )
    ntc_result = write_outputs(
        ntc,
        tensor,
        train,
        args.ntc_output_dir.expanduser().resolve(),
        "non-negative 20-zone tensor completion rerun",
    )
    comparison_columns = [
        "method",
        "predicted_february_without_congestion_pricing",
        "observed_february_with_congestion_pricing",
        "difference_predicted_minus_observed",
        "percent_difference",
        "initial_objective",
        "final_objective",
        "objective_reduction_percent",
        "final_negative_predicted_entries",
        "minimum_predicted_value",
        "maximum_predicted_value",
        "mean_predicted_value",
        "median_predicted_value",
    ]
    comparison = pd.DataFrame([standard_result, ntc_result])[comparison_columns]
    comparison_path = args.ntc_output_dir.expanduser().resolve() / "standard_vs_ntc_rerun_debug_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:,.6f}"))
    print()
    print(pd.DataFrame([ntc_result]).to_string(index=False, float_format=lambda value: f"{value:,.6f}"))


if __name__ == "__main__":
    main()
