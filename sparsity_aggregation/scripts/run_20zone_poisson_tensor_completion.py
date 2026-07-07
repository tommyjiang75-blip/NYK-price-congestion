#!/usr/bin/env python3
"""
Poisson tensor completion for the 20-zone aggregated NYC congestion-pricing tensor.

This script is intentionally separate from the non-negative squared-error tensor
completion experiment. It optimizes the Poisson negative log-likelihood:

    sum(lambda_ijt - y_ijt * log(lambda_ijt + eps))

using non-negative CP factors and multiplicative Poisson updates.
"""

from __future__ import annotations

import argparse
import os
import sys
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


EPS = 1e-8


def objective_reduction_percent(initial: float, final: float) -> float:
    denominator = abs(initial)
    return 100.0 * (initial - final) / denominator if denominator else np.nan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 20-zone Poisson tensor completion.")
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20240625)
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
        / "20zone_poisson_tensor_completion",
    )
    return parser.parse_args()


def load_aggregated_tensor(aggregated_dir: Path) -> np.ndarray:
    tensor_path = aggregated_dir / "aggregated_20zone_tensor.npz"
    if not tensor_path.exists():
        raise FileNotFoundError(
            f"Missing {tensor_path}. Run the 20-zone aggregation experiment first."
        )
    with np.load(tensor_path, allow_pickle=True) as data:
        tensor = data["tensor"].astype(np.float64)
    if tensor.shape != agg.AGG_SHAPE:
        raise ValueError(f"Expected tensor shape {agg.AGG_SHAPE}, got {tensor.shape}")
    return tensor


def predict(W: np.ndarray, V: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.einsum("ir,jr,tr->ijt", W, V, X, optimize=True)


def poisson_nll(Y: np.ndarray, W: np.ndarray, V: np.ndarray, X: np.ndarray) -> float:
    lam = np.maximum(predict(W, V, X), EPS)
    return float(np.sum(lam - Y * np.log(lam + EPS)))


def normalize_columns(W: np.ndarray, V: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    for r in range(W.shape[1]):
        w_sum = max(float(W[:, r].sum()), EPS)
        v_sum = max(float(V[:, r].sum()), EPS)
        W[:, r] /= w_sum
        V[:, r] /= v_sum
        X[:, r] *= w_sum * v_sum
    return W, V, X


def same_hour_of_week_forecast(X_train: np.ndarray) -> np.ndarray:
    X = np.zeros((ct.N_TIME, X_train.shape[1]), dtype=np.float64)
    X[ct.TRAINING_TIME] = X_train
    timestamps = pd.date_range(ct.TENSOR_START, periods=ct.N_TIME, freq="h")
    train_codes = (
        timestamps[: ct.FEBRUARY_START_INDEX].dayofweek.to_numpy() * 24
        + timestamps[: ct.FEBRUARY_START_INDEX].hour.to_numpy()
    )
    global_mean = np.maximum(X_train.mean(axis=0), EPS)
    for t in ct.FEBRUARY_TIME:
        code = timestamps[t].dayofweek * 24 + timestamps[t].hour
        matches = np.flatnonzero(train_codes == code)
        X[t] = np.maximum(X_train[matches].mean(axis=0), EPS) if matches.size else global_mean
    return np.maximum(X, EPS)


def fit_poisson_cp(Y: np.ndarray, rank: int, iterations: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    I, J, T = Y.shape
    W = rng.uniform(0.5, 1.5, size=(I, rank))
    V = rng.uniform(0.5, 1.5, size=(J, rank))
    X = rng.uniform(0.5, 1.5, size=(T, rank))
    W = np.maximum(W, EPS)
    V = np.maximum(V, EPS)
    X = np.maximum(X, EPS)
    W, V, X = normalize_columns(W, V, X)

    history = []
    initial = poisson_nll(Y, W, V, X)
    history.append(
        {
            "iteration": 0,
            "poisson_negative_log_likelihood": initial,
            "objective_reduction_percent": 0.0,
        }
    )
    current = initial
    for iteration in range(1, iterations + 1):
        lam = np.maximum(predict(W, V, X), EPS)
        ratio = Y / lam
        numerator = np.einsum("ijt,jr,tr->ir", ratio, V, X, optimize=True)
        denominator = np.maximum(V.sum(axis=0) * X.sum(axis=0), EPS)
        W *= numerator / denominator
        W = np.maximum(W, EPS)

        lam = np.maximum(predict(W, V, X), EPS)
        ratio = Y / lam
        numerator = np.einsum("ijt,ir,tr->jr", ratio, W, X, optimize=True)
        denominator = np.maximum(W.sum(axis=0) * X.sum(axis=0), EPS)
        V *= numerator / denominator
        V = np.maximum(V, EPS)

        lam = np.maximum(predict(W, V, X), EPS)
        ratio = Y / lam
        numerator = np.einsum("ijt,ir,jr->tr", ratio, W, V, optimize=True)
        denominator = np.maximum(W.sum(axis=0) * V.sum(axis=0), EPS)
        X *= numerator / denominator
        X = np.maximum(X, EPS)

        W, V, X = normalize_columns(W, V, X)
        current = poisson_nll(Y, W, V, X)
        history.append(
            {
                "iteration": iteration,
                "poisson_negative_log_likelihood": current,
                "objective_reduction_percent": objective_reduction_percent(initial, current),
            }
        )
    return W, V, X, history


def plot_loss(history: list[dict], output_dir: Path) -> None:
    trace = pd.DataFrame(history)
    trace.to_csv(output_dir / "poisson_20zone_loss_trace.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = trace[trace["iteration"] > 0]
    ax.plot(
        plotted["iteration"],
        plotted["poisson_negative_log_likelihood"],
        linewidth=1.8,
    )
    ax.set_title("20-Zone Poisson Tensor Completion Loss")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Poisson negative log-likelihood")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "poisson_20zone_loss.png", dpi=200)
    plt.close(fig)


def method_row_from_standard(path: Path) -> dict:
    if path.exists():
        row = pd.read_csv(path).iloc[0]
        return {
            "method": "standard 20-zone tensor completion",
            "predicted February": float(row["predicted_february_without_congestion_pricing"]),
            "observed February": float(row["observed_february_with_congestion_pricing"]),
            "difference": float(row["difference_predicted_minus_observed"]),
            "percent difference": float(row["percent_difference"]),
            "objective type": "squared error",
            "final objective": float(row["final_objective"]),
            "negative predicted entries": 0,
            "minimum predicted value/rate": 0.0005239843740127981,
            "interpretation": "Squared-error CP baseline on the aggregated 20-zone tensor.",
        }
    return {
        "method": "standard 20-zone tensor completion",
        "predicted February": 3273264.707031,
        "observed February": 3577512.0,
        "difference": -304247.292969,
        "percent difference": -8.504438,
        "objective type": "squared error",
        "final objective": 51.718784,
        "negative predicted entries": 0,
        "minimum predicted value/rate": 0.000524,
        "interpretation": "Squared-error CP baseline on the aggregated 20-zone tensor.",
    }


def method_row_from_ntc(path: Path) -> dict:
    if path.exists():
        row = pd.read_csv(path).iloc[0]
        return {
            "method": "non-negative 20-zone tensor completion",
            "predicted February": float(row["predicted_february_without_congestion_pricing"]),
            "observed February": float(row["observed_february_with_congestion_pricing"]),
            "difference": float(row["difference_predicted_minus_observed"]),
            "percent difference": float(row["percent_difference"]),
            "objective type": "squared error with non-negative factors",
            "final objective": float(row["final_objective"]),
            "negative predicted entries": int(row["number_of_negative_predicted_entries"]),
            "minimum predicted value/rate": float(row["minimum_predicted_value"]),
            "interpretation": "Explicitly non-negative squared-error CP model.",
        }
    return {
        "method": "non-negative 20-zone tensor completion",
        "predicted February": 3273264.353256,
        "observed February": 3577512.0,
        "difference": -304247.646744,
        "percent difference": -8.504448,
        "objective type": "squared error with non-negative factors",
        "final objective": 51.718796,
        "negative predicted entries": 0,
        "minimum predicted value/rate": 0.000524,
        "interpretation": "Explicitly non-negative squared-error CP model.",
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tensor = load_aggregated_tensor(args.aggregated_dir.expanduser().resolve())
    Y_train = tensor[:, :, ct.TRAINING_TIME]
    observed_february = float(tensor[:, :, ct.FEBRUARY_TIME].sum(dtype=np.float64))

    W, V, X_train, history = fit_poisson_cp(
        Y_train, args.rank, args.iterations, args.seed
    )
    X = same_hour_of_week_forecast(X_train)
    feb_lambda = predict(W, V, X[ct.FEBRUARY_TIME])
    predicted_february = float(feb_lambda.sum(dtype=np.float64))
    difference = predicted_february - observed_february
    initial = float(history[0]["poisson_negative_log_likelihood"])
    final = float(history[-1]["poisson_negative_log_likelihood"])
    summary = {
        "tensor_shape": str(agg.AGG_SHAPE),
        "rank": args.rank,
        "outer_loop_iterations": args.iterations,
        "inner_loop_factor_updates": args.iterations * 3,
        "initial_poisson_negative_log_likelihood": initial,
        "final_poisson_negative_log_likelihood": final,
        "objective_reduction_percent": objective_reduction_percent(initial, final),
        "predicted_february_without_congestion_pricing": predicted_february,
        "observed_february_with_congestion_pricing": observed_february,
        "difference_predicted_minus_observed": difference,
        "percent_difference": ct.safe_pct(difference, observed_february),
        "number_of_negative_factor_entries": int(
            np.count_nonzero(W < 0)
            + np.count_nonzero(V < 0)
            + np.count_nonzero(X < 0)
        ),
        "number_of_negative_predicted_entries": int(np.count_nonzero(feb_lambda < 0)),
        "minimum_predicted_rate_lambda": float(feb_lambda.min()),
        "maximum_predicted_rate_lambda": float(feb_lambda.max()),
        "mean_predicted_rate_lambda": float(feb_lambda.mean(dtype=np.float64)),
        "median_predicted_rate_lambda": float(np.median(feb_lambda)),
    }
    pd.DataFrame([summary]).to_csv(
        output_dir / "poisson_20zone_counterfactual_summary.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "prediction_scope": "february_dense_20x20x672",
                "number_of_entries": int(feb_lambda.size),
                "number_of_negative_predicted_entries": summary[
                    "number_of_negative_predicted_entries"
                ],
                "minimum_predicted_rate_lambda": summary["minimum_predicted_rate_lambda"],
                "maximum_predicted_rate_lambda": summary["maximum_predicted_rate_lambda"],
                "mean_predicted_rate_lambda": summary["mean_predicted_rate_lambda"],
                "median_predicted_rate_lambda": summary["median_predicted_rate_lambda"],
                "total_predicted_rate": predicted_february,
            }
        ]
    ).to_csv(output_dir / "poisson_20zone_prediction_diagnostics.csv", index=False)
    plot_loss(history, output_dir)

    standard_path = (
        REPO_DIR
        / "sparsity_aggregation"
        / "outputs"
        / "aggregated_20zone_tensor"
        / "aggregated_20zone_final_result.csv"
    )
    ntc_path = (
        REPO_DIR
        / "sparsity_aggregation"
        / "outputs"
        / "20zone_nonnegative_tensor_completion"
        / "ntc_20zone_counterfactual_summary.csv"
    )
    comparison = pd.DataFrame(
        [
            method_row_from_standard(standard_path),
            method_row_from_ntc(ntc_path),
            {
                "method": "Poisson 20-zone tensor completion",
                "predicted February": predicted_february,
                "observed February": observed_february,
                "difference": difference,
                "percent difference": ct.safe_pct(difference, observed_february),
                "objective type": "Poisson negative log-likelihood",
                "final objective": final,
                "negative predicted entries": summary[
                    "number_of_negative_predicted_entries"
                ],
                "minimum predicted value/rate": summary["minimum_predicted_rate_lambda"],
                "interpretation": "Count-data CP model with non-negative Poisson rates.",
            },
        ]
    )
    comparison.to_csv(
        output_dir / "standard_vs_ntc_vs_poisson_20zone_comparison.csv", index=False
    )
    print(pd.DataFrame([summary]).to_string(index=False, float_format=lambda x: f"{x:,.6f}"))
    print()
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:,.6f}"))


if __name__ == "__main__":
    main()
