#!/usr/bin/env python3
"""Fast full-dense ALS debug rerun for standard vs non-negative 20-zone CP."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20240625)
    parser.add_argument("--ridge", type=float, default=1e-6)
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


def load_tensor(path: Path) -> np.ndarray:
    with np.load(path / "aggregated_20zone_tensor.npz", allow_pickle=True) as data:
        return data["tensor"].astype(np.float64)


def khatri_rao(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.einsum("ir,jr->ijr", A, B, optimize=True).reshape(A.shape[0] * B.shape[0], A.shape[1])


def predict(W: np.ndarray, V: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.einsum("ir,jr,tr->ijt", W, V, X, optimize=True)


def objective(Y: np.ndarray, W: np.ndarray, V: np.ndarray, X: np.ndarray) -> float:
    residual = predict(W, V, X) - Y
    return 0.5 * float(np.sum(residual * residual))


def als_update(Y_unfold: np.ndarray, KR: np.ndarray, ridge: float) -> np.ndarray:
    gram = KR.T @ KR + ridge * np.eye(KR.shape[1])
    return (Y_unfold @ KR) @ np.linalg.inv(gram)


def same_hour_forecast(X: np.ndarray, constrained: bool) -> np.ndarray:
    forecast = X.copy()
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
    return np.maximum(forecast, 0.0) if constrained else forecast


def run_method(
    tensor: np.ndarray,
    rank: int,
    iterations: int,
    seed: int,
    ridge: float,
    constrained: bool,
    output_dir: Path,
    method: str,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    Y_raw = tensor[:, :, ct.TRAINING_TIME]
    scale = float(np.percentile(Y_raw[Y_raw > 0], 99))
    Y = Y_raw / scale
    I, J, T = Y.shape
    rng = np.random.default_rng(seed)
    W = rng.normal(0.15, 0.08, size=(I, rank))
    V = rng.normal(0.15, 0.08, size=(J, rank))
    X_train = rng.normal(0.15, 0.08, size=(T, rank))
    if constrained:
        W = np.maximum(W, 0.0)
        V = np.maximum(V, 0.0)
        X_train = np.maximum(X_train, 0.0)
    initial = objective(Y, W, V, X_train)
    trace = [{"iteration": 0, "objective": initial, "objective_reduction_percent": 0.0}]
    projection_rows = []
    Y1 = Y.reshape(I, J * T)
    Y2 = Y.transpose(1, 0, 2).reshape(J, I * T)
    Y3 = Y.transpose(2, 0, 1).reshape(T, I * J)
    for iteration in range(1, iterations + 1):
        candidate = als_update(Y1, khatri_rao(V, X_train), ridge)
        projection_rows.append({"iteration": iteration, "factor": "W", "negative_entries_before_projection": int(np.count_nonzero(candidate < 0))})
        W = np.maximum(candidate, 0.0) if constrained else candidate
        candidate = als_update(Y2, khatri_rao(W, X_train), ridge)
        projection_rows.append({"iteration": iteration, "factor": "V", "negative_entries_before_projection": int(np.count_nonzero(candidate < 0))})
        V = np.maximum(candidate, 0.0) if constrained else candidate
        candidate = als_update(Y3, khatri_rao(W, V), ridge)
        projection_rows.append({"iteration": iteration, "factor": "X", "negative_entries_before_projection": int(np.count_nonzero(candidate < 0))})
        X_train = np.maximum(candidate, 0.0) if constrained else candidate
        current = objective(Y, W, V, X_train)
        trace.append({"iteration": iteration, "objective": current, "objective_reduction_percent": ct.safe_pct(initial - current, initial)})
    X = np.zeros((ct.N_TIME, rank), dtype=np.float64)
    X[ct.TRAINING_TIME] = X_train
    X = same_hour_forecast(X, constrained)
    feb_pred = predict(W, V, X[ct.FEBRUARY_TIME]) * scale
    observed = float(tensor[:, :, ct.FEBRUARY_TIME].sum())
    predicted = float(feb_pred.sum())
    projection = pd.DataFrame(projection_rows)
    averages = {
        f"average_negative_entries_in_{factor}_before_projection": float(
            projection.loc[projection["factor"] == factor, "negative_entries_before_projection"].mean()
        )
        for factor in ("W", "V", "X")
    }
    result = {
        "method": method,
        "tensor_shape": str(agg.AGG_SHAPE),
        "rank": rank,
        "outer_loop_iterations": iterations,
        "inner_loop_factor_updates": iterations * 3,
        "initial_objective": initial,
        "final_objective": trace[-1]["objective"],
        "objective_reduction_percent": trace[-1]["objective_reduction_percent"],
        "predicted_february_without_congestion_pricing": predicted,
        "observed_february_with_congestion_pricing": observed,
        "difference_predicted_minus_observed": predicted - observed,
        "percent_difference": ct.safe_pct(predicted - observed, observed),
        "final_negative_entries_in_W": int(np.count_nonzero(W < 0)),
        "final_negative_entries_in_V": int(np.count_nonzero(V < 0)),
        "final_negative_entries_in_X": int(np.count_nonzero(X < 0)),
        "final_negative_predicted_entries": int(np.count_nonzero(feb_pred < 0)),
        "minimum_predicted_value": float(feb_pred.min()),
        "maximum_predicted_value": float(feb_pred.max()),
        "mean_predicted_value": float(feb_pred.mean()),
        "median_predicted_value": float(np.median(feb_pred)),
        **averages,
    }
    pd.DataFrame(trace).to_csv(output_dir / "loss_trace.csv", index=False)
    projection.to_csv(output_dir / "projection_debug_trace.csv", index=False)
    pd.DataFrame([result]).to_csv(output_dir / "counterfactual_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    trace_df = pd.DataFrame(trace)
    ax.plot(trace_df.loc[trace_df["iteration"] > 0, "iteration"], trace_df.loc[trace_df["iteration"] > 0, "objective"])
    ax.set_title(f"{method} Loss")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Tensor completion objective")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "loss.png", dpi=200)
    plt.close(fig)
    return result


def main() -> None:
    args = parse_args()
    tensor = load_tensor(args.aggregated_dir)
    standard = run_method(tensor, args.rank, args.iterations, args.seed, args.ridge, False, args.standard_output_dir, "standard 20-zone tensor completion rerun")
    ntc = run_method(tensor, args.rank, args.iterations, args.seed, args.ridge, True, args.ntc_output_dir, "non-negative 20-zone tensor completion rerun")
    cols = [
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
    comparison = pd.DataFrame([standard, ntc])[cols]
    comparison.to_csv(args.ntc_output_dir / "standard_vs_ntc_rerun_debug_comparison.csv", index=False)
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:,.6f}"))
    print()
    print(pd.DataFrame([ntc]).to_string(index=False, float_format=lambda value: f"{value:,.6f}"))


if __name__ == "__main__":
    main()
