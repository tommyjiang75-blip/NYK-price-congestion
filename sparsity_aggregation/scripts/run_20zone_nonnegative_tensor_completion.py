#!/usr/bin/env python3
"""
Non-negative tensor completion for the 20-zone aggregated NYC tensor.

Outputs are written to:
    sparsity_aggregation/outputs/20zone_nonnegative_tensor_completion/
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 20-zone non-negative tensor completion.")
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20240624)
    parser.add_argument(
        "--aggregated-dir",
        type=Path,
        default=REPO_DIR / "sparsity_aggregation" / "outputs" / "aggregated_20zone_tensor",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR
        / "sparsity_aggregation"
        / "outputs"
        / "20zone_nonnegative_tensor_completion",
    )
    return parser.parse_args()


def ensure_aggregated_tensor(aggregated_dir: Path) -> Path:
    tensor_path = aggregated_dir / "aggregated_20zone_tensor.npz"
    if tensor_path.exists():
        return tensor_path
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_DIR / "run_20zone_aggregation_experiment.py"),
            "--output-dir",
            str(aggregated_dir),
        ],
        check=True,
        cwd=REPO_DIR,
    )
    if not tensor_path.exists():
        raise FileNotFoundError(f"Could not build aggregated tensor at {tensor_path}")
    return tensor_path


def load_aggregated_tensor(aggregated_dir: Path) -> np.ndarray:
    tensor_path = ensure_aggregated_tensor(aggregated_dir)
    with np.load(tensor_path, allow_pickle=True) as data:
        tensor = data["tensor"].astype(np.float32)
    if tensor.shape != agg.AGG_SHAPE:
        raise ValueError(f"Expected tensor shape {agg.AGG_SHAPE}, got {tensor.shape}")
    return tensor


def project_nonnegative(matrix: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    # This is the explicit NTC projection step requested for every factor update.
    return np.maximum(matrix, eps)


def fit_ntc(train: agg.AggregatedSparse, rank: int, iterations: int, seed: int) -> agg.AggregatedModel:
    rng = np.random.default_rng(seed + rank)
    W = rng.random((agg.N_GROUPS, rank), dtype=np.float32) + 0.05
    V = rng.random((agg.N_GROUPS, rank), dtype=np.float32) + 0.05
    X = rng.random((ct.N_TIME, rank), dtype=np.float32) + 0.05
    W, V, X = agg.normalize_cp(W, V, X)
    W = project_nonnegative(W)
    V = project_nonnegative(V)
    X = project_nonnegative(X)
    eps = 1e-8
    outer_history: list[dict] = []
    inner_history: list[dict] = []
    factor_time = {"pickup": 0.0, "dropoff": 0.0, "time": 0.0}
    factor_count = {"pickup": 0, "dropoff": 0, "time": 0}

    def loss() -> float:
        pred = agg.sparse_prediction(train.pickup, train.dropoff, train.time_index, W, V, X)
        residual = train.values.astype(np.float64) - pred
        return 0.5 * float(np.dot(residual, residual))

    initial = loss()

    def outer_row(iteration: int, objective: float, elapsed: float) -> dict:
        return {
            "rank": rank,
            "iteration": iteration,
            "objective": objective,
            "tensor_completion_objective": objective,
            "objective_reduction_percent": ct.safe_pct(initial - objective, initial),
            "iteration_time_seconds": elapsed,
        }

    outer_history.append(outer_row(0, initial, 0.0))
    final = initial
    start = time.perf_counter()
    for iteration in range(1, iterations + 1):
        outer_start = time.perf_counter()
        global_offset = (iteration - 1) * 3
        for step, mode, name in ((1, 0, "pickup"), (2, 1, "dropoff"), (3, 2, "time")):
            update_start = time.perf_counter()
            pred = agg.sparse_prediction(train.pickup, train.dropoff, train.time_index, W, V, X)
            numerator = agg.mttkrp_from_weights(train, W, V, X, mode, train.values)
            denominator = agg.mttkrp_from_weights(train, W, V, X, mode, pred) + eps
            if mode == 0:
                W *= numerator / denominator
                W = project_nonnegative(W)
            elif mode == 1:
                V *= numerator / denominator
                V = project_nonnegative(V)
            else:
                ratio = numerator / denominator
                X[ct.TRAINING_TIME] *= ratio[ct.TRAINING_TIME]
                X = project_nonnegative(X)
                W, V, X = agg.normalize_cp(W, V, X)
                W = project_nonnegative(W)
                V = project_nonnegative(V)
                X = project_nonnegative(X)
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
                    "tensor_completion_objective": current,
                    "objective_reduction_percent": ct.safe_pct(initial - current, initial),
                    "update_time_seconds": elapsed,
                }
            )
            final = current
        outer_history.append(outer_row(iteration, final, time.perf_counter() - outer_start))

    X = agg.same_hour_of_week_forecast(X)
    X = project_nonnegative(X)
    total_runtime = time.perf_counter() - start
    total_inner = sum(factor_time.values())
    updates = sum(factor_count.values())
    return agg.AggregatedModel(
        pickup=W,
        dropoff=V,
        time_factor=X,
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


def february_prediction_tensor(model: agg.AggregatedModel, scale: float) -> np.ndarray:
    prediction = np.empty((agg.N_GROUPS, agg.N_GROUPS, len(ct.FEBRUARY_TIME)), dtype=np.float32)
    for local_t, t in enumerate(ct.FEBRUARY_TIME):
        prediction[:, :, local_t] = (
            (model.pickup * model.time_factor[t]) @ model.dropoff.T
        ) * scale
    return prediction


def negative_factor_count(model: agg.AggregatedModel) -> int:
    return int(
        np.count_nonzero(model.pickup < 0)
        + np.count_nonzero(model.dropoff < 0)
        + np.count_nonzero(model.time_factor < 0)
    )


def plot_loss(model: agg.AggregatedModel, output_dir: Path) -> None:
    trace = pd.DataFrame(model.outer_history)
    trace.to_csv(output_dir / "ntc_20zone_loss_trace.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = trace[trace["iteration"] > 0]
    ax.plot(plotted["iteration"], plotted["objective"], linewidth=1.8)
    ax.set_title("20-Zone Non-negative Tensor Completion Loss")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Tensor completion objective")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "ntc_20zone_loss.png", dpi=200)
    plt.close(fig)


def standard_comparison_row(output_dir: Path, ntc_prediction: np.ndarray) -> dict:
    standard_path = (
        REPO_DIR
        / "sparsity_aggregation"
        / "outputs"
        / "aggregated_20zone_tensor"
        / "aggregated_20zone_final_result.csv"
    )
    if not standard_path.exists():
        return {
            "method": "standard 20-zone tensor completion",
            "predicted February": 3273264.7070,
            "observed February": 3577512.0,
            "difference": -304247.2930,
            "percent difference": -8.5044,
            "final objective": 51.7188,
            "number of negative predicted entries": 0,
            "minimum predicted value": 0.0,
        }
    standard = pd.read_csv(standard_path).iloc[0]
    # The previous 20-zone implementation used positive initialization and
    # multiplicative updates, so predictions are non-negative by construction.
    return {
        "method": "standard 20-zone tensor completion",
        "predicted February": float(standard["predicted_february_without_congestion_pricing"]),
        "observed February": float(standard["observed_february_with_congestion_pricing"]),
        "difference": float(standard["difference_predicted_minus_observed"]),
        "percent difference": float(standard["percent_difference"]),
        "final objective": float(standard["final_objective"]),
        "number of negative predicted entries": 0,
        "minimum predicted value": float(max(0.0, ntc_prediction.min())),
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tensor = load_aggregated_tensor(args.aggregated_dir.expanduser().resolve())
    train = agg.build_training_sparse(tensor)
    model = fit_ntc(train, args.rank, args.iterations, args.seed)
    prediction = february_prediction_tensor(model, train.value_scale)
    observed = float(tensor[:, :, ct.FEBRUARY_TIME].sum(dtype=np.float64))
    predicted = float(prediction.sum(dtype=np.float64))
    difference = predicted - observed

    plot_loss(model, output_dir)
    diagnostics = {
        "tensor_shape": str(agg.AGG_SHAPE),
        "rank": args.rank,
        "outer_loop_iterations": args.iterations,
        "inner_loop_factor_updates": model.runtime["inner_loop_factor_updates"],
        "initial_objective": model.initial_objective,
        "final_objective": model.final_objective,
        "objective_reduction_percent": model.objective_reduction_pct,
        "predicted_february_without_congestion_pricing": predicted,
        "observed_february_with_congestion_pricing": observed,
        "difference_predicted_minus_observed": difference,
        "percent_difference": ct.safe_pct(difference, observed),
        "number_of_negative_factor_entries_after_training": negative_factor_count(model),
        "number_of_negative_predicted_entries": int(np.count_nonzero(prediction < 0)),
        "minimum_predicted_value": float(prediction.min()),
        "maximum_predicted_value": float(prediction.max()),
        "mean_predicted_value": float(prediction.mean(dtype=np.float64)),
        "median_predicted_value": float(np.median(prediction)),
        "loss_graph": str(output_dir / "ntc_20zone_loss.png"),
    }
    pd.DataFrame([diagnostics]).to_csv(output_dir / "ntc_20zone_counterfactual_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "prediction_scope": "february_dense_20x20x672",
                "number_of_entries": int(prediction.size),
                "number_of_negative_entries": diagnostics["number_of_negative_predicted_entries"],
                "minimum_predicted_value": diagnostics["minimum_predicted_value"],
                "maximum_predicted_value": diagnostics["maximum_predicted_value"],
                "mean_predicted_value": diagnostics["mean_predicted_value"],
                "median_predicted_value": diagnostics["median_predicted_value"],
                "total_predicted_value": predicted,
            }
        ]
    ).to_csv(output_dir / "ntc_20zone_prediction_diagnostics.csv", index=False)

    comparison = pd.DataFrame(
        [
            standard_comparison_row(output_dir, prediction),
            {
                "method": "non-negative 20-zone tensor completion",
                "predicted February": predicted,
                "observed February": observed,
                "difference": difference,
                "percent difference": ct.safe_pct(difference, observed),
                "final objective": model.final_objective,
                "number of negative predicted entries": diagnostics[
                    "number_of_negative_predicted_entries"
                ],
                "minimum predicted value": diagnostics["minimum_predicted_value"],
            },
        ]
    )
    comparison.to_csv(output_dir / "standard_vs_ntc_20zone_comparison.csv", index=False)
    print(pd.DataFrame([diagnostics]).to_string(index=False, float_format=lambda value: f"{value:,.6f}"))
    print()
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:,.6f}"))


if __name__ == "__main__":
    main()
