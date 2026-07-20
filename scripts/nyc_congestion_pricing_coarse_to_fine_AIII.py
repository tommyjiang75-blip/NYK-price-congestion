#!/usr/bin/env python3
"""
RO-A Challenge A-III coarse-to-fine hierarchical tensor completion pipeline.

Stages:
  1. Coarse tensor completion on daily/weekly OD totals.
  2. Fine hourly tensor completion with spatial/temporal regularization and
     reweighted losses.
  3. Probability disaggregation of coarse February counterfactual totals back
     to hourly OD predictions.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import nyc_congestion_pricing_continuous_time_tensor_completion as base


FEBRUARY_START = pd.Timestamp("2025-02-01 00:00:00")
FEBRUARY_END = pd.Timestamp("2025-03-01 00:00:00")
SCALE_TARGET = 1e8
SCALE_EPS = 1e-8


@dataclass
class CoarseSparseTensor:
    pickup: np.ndarray
    dropoff: np.ndarray
    coarse_index: np.ndarray
    values: np.ndarray
    shape: tuple[int, int, int]


@dataclass
class CoarseModel:
    pickup: np.ndarray
    dropoff: np.ndarray
    coarse_time: np.ndarray
    rank: int
    iterations: int
    value_scale: float
    loss_trace: list[dict]


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="RO-A A-III coarse-to-fine NYC congestion-pricing tensor pipeline."
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir.parent / "outputs" / "audited_prepolicy_aiii_rank12",
    )
    parser.add_argument("--coarse-unit", choices=["day", "week"], default="day")
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--temporal-lag-order", type=int, default=3)
    parser.add_argument("--differencing-lag", type=int, default=24)
    parser.add_argument("--temporal-ridge", type=float, default=1.0)
    parser.add_argument(
        "--forecast-method", choices=("hour-of-week", "var"), default="hour-of-week"
    )
    parser.add_argument("--alpha-rec", type=float, default=1.0)
    parser.add_argument("--alpha-spatial", type=float, default=1e-4)
    parser.add_argument("--alpha-temporal", type=float, default=1e-4)
    parser.add_argument("--smoothing-lambda", type=float, default=10.0)
    parser.add_argument("--min-od-count", type=float, default=20.0)
    parser.add_argument("--min-pickup-count", type=float, default=100.0)
    parser.add_argument("--min-dropoff-count", type=float, default=100.0)
    return parser.parse_args()


def coarse_hours(coarse_unit: str) -> int:
    return 24 if coarse_unit == "day" else 168


def build_coarse_period_mapping(coarse_unit: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    hours_per_period = coarse_hours(coarse_unit)
    timestamps = pd.date_range(base.TENSOR_START, periods=base.N_TIME, freq="h")
    coarse_index = np.arange(base.N_TIME, dtype=np.int64) // hours_per_period
    hour_in_coarse = np.arange(base.N_TIME, dtype=np.int64) % hours_per_period
    hourly = pd.DataFrame(
        {
            "time_index": np.arange(base.N_TIME, dtype=np.int64),
            "timestamp": timestamps,
            "coarse_index": coarse_index,
            "hour_in_coarse": hour_in_coarse,
        }
    )
    hourly["is_training_hour"] = hourly["timestamp"] < base.POLICY_START
    hourly["is_february_hour"] = (
        (hourly["timestamp"] >= FEBRUARY_START) & (hourly["timestamp"] < FEBRUARY_END)
    )

    rows = []
    for idx, group in hourly.groupby("coarse_index", sort=True):
        start = group["timestamp"].min()
        end_exclusive = group["timestamp"].max() + pd.Timedelta(hours=1)
        valid_hours = len(group)
        training_hours = int(group["is_training_hour"].sum())
        february_hours = int(group["is_february_hour"].sum())
        if february_hours and training_hours:
            period_type = "mixed_boundary"
        elif february_hours:
            period_type = "february"
        elif training_hours:
            period_type = "training"
        else:
            period_type = "other"
        rows.append(
            {
                "coarse_index": int(idx),
                "coarse_unit": coarse_unit,
                "hours_per_coarse_period": hours_per_period,
                "period_start": start,
                "period_end_exclusive": end_exclusive,
                "valid_hours": valid_hours,
                "complete_period": valid_hours == hours_per_period,
                "training_hours": training_hours,
                "february_hours": february_hours,
                "period_type": period_type,
            }
        )
    periods = pd.DataFrame(rows)
    return hourly, periods


def aggregate_to_coarse(
    tensor: base.SparseTensor, hourly_map: pd.DataFrame, n_periods: int
) -> CoarseSparseTensor:
    hour_to_coarse = hourly_map.set_index("time_index")["coarse_index"].to_numpy(np.int64)
    coarse_index = hour_to_coarse[tensor.time_index]
    flat = (
        (tensor.pickup.astype(np.int64) * base.N_ZONES + tensor.dropoff.astype(np.int64))
        * n_periods
        + coarse_index
    )
    summed = np.bincount(flat, weights=tensor.values.astype(np.float64))
    nz = np.flatnonzero(summed)
    od = nz // n_periods
    return CoarseSparseTensor(
        pickup=(od // base.N_ZONES).astype(np.int64),
        dropoff=(od % base.N_ZONES).astype(np.int64),
        coarse_index=(nz % n_periods).astype(np.int64),
        values=summed[nz].astype(np.float32),
        shape=(base.N_ZONES, base.N_ZONES, n_periods),
    )


def subset_coarse_training(
    coarse: CoarseSparseTensor, train_periods: np.ndarray
) -> tuple[CoarseSparseTensor, dict[int, int]]:
    period_to_local = {int(period): pos for pos, period in enumerate(train_periods)}
    mask = np.isin(coarse.coarse_index, train_periods)
    local_time = np.array(
        [period_to_local[int(period)] for period in coarse.coarse_index[mask]],
        dtype=np.int64,
    )
    values = coarse.values[mask].astype(np.float32)
    positive = values[values > 0]
    scale = float(np.percentile(positive, 99)) if positive.size else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    train = CoarseSparseTensor(
        pickup=coarse.pickup[mask].astype(np.int64),
        dropoff=coarse.dropoff[mask].astype(np.int64),
        coarse_index=local_time,
        values=(values / scale).astype(np.float32),
        shape=(base.N_ZONES, base.N_ZONES, len(train_periods)),
    )
    return train, {"value_scale": scale}


def normalize_cp_time(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eps = 1e-10
    for r in range(A.shape[1]):
        a_norm = max(float(np.linalg.norm(A[:, r])), eps)
        b_norm = max(float(np.linalg.norm(B[:, r])), eps)
        c_norm = max(float(np.linalg.norm(C[:, r])), eps)
        scale = (a_norm * b_norm * c_norm) ** (1.0 / 3.0)
        A[:, r] *= scale / a_norm
        B[:, r] *= scale / b_norm
        C[:, r] *= scale / c_norm
    return A, B, C


def coarse_prediction_values(coarse: CoarseSparseTensor, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    pred = np.zeros(len(coarse.values), dtype=np.float64)
    for r in range(A.shape[1]):
        pred += A[coarse.pickup, r] * B[coarse.dropoff, r] * C[coarse.coarse_index, r]
    return pred


def coarse_cp_norm(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> float:
    return float(np.sum((A.T @ A) * (B.T @ B) * (C.T @ C)))


def coarse_loss(coarse: CoarseSparseTensor, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> float:
    x = coarse.values.astype(np.float64)
    pred = coarse_prediction_values(coarse, A, B, C)
    return 0.5 * (float(np.dot(x, x)) - 2.0 * float(np.dot(x, pred)) + coarse_cp_norm(A, B, C))


def coarse_mttkrp(coarse: CoarseSparseTensor, A: np.ndarray, B: np.ndarray, C: np.ndarray, mode: int) -> np.ndarray:
    rank = A.shape[1]
    values = coarse.values.astype(np.float64)
    out = np.zeros((coarse.shape[mode], rank), dtype=np.float64)
    i, j, k = coarse.pickup, coarse.dropoff, coarse.coarse_index
    if mode == 0:
        for r in range(rank):
            out[:, r] = np.bincount(i, weights=values * B[j, r] * C[k, r], minlength=coarse.shape[0])
    elif mode == 1:
        for r in range(rank):
            out[:, r] = np.bincount(j, weights=values * A[i, r] * C[k, r], minlength=coarse.shape[1])
    elif mode == 2:
        for r in range(rank):
            out[:, r] = np.bincount(k, weights=values * A[i, r] * B[j, r], minlength=coarse.shape[2])
    else:
        raise ValueError(mode)
    return out


def fit_coarse_cp(
    coarse_train: CoarseSparseTensor, rank: int, iterations: int, seed: int, value_scale: float
) -> CoarseModel:
    rng = np.random.default_rng(seed + 10_000 + rank)
    I, J, K = coarse_train.shape
    A = rng.random((I, rank), dtype=np.float32) + 0.05
    B = rng.random((J, rank), dtype=np.float32) + 0.05
    C = rng.random((K, rank), dtype=np.float32) + 0.05
    A, B, C = normalize_cp_time(A, B, C)
    eps = 1e-8
    initial = coarse_loss(coarse_train, A, B, C)
    trace = [
        {
            "iteration": 0,
            "reconstruction_loss": initial,
            "normalized_loss": 1.0,
            "loss_reduction_pct": 0.0,
        }
    ]
    loss = initial
    for iteration in range(1, iterations + 1):
        numerator = coarse_mttkrp(coarse_train, A, B, C, mode=0)
        denominator = A @ ((B.T @ B) * (C.T @ C)) + eps
        A = np.maximum(A * numerator / denominator, eps)

        numerator = coarse_mttkrp(coarse_train, A, B, C, mode=1)
        denominator = B @ ((A.T @ A) * (C.T @ C)) + eps
        B = np.maximum(B * numerator / denominator, eps)

        numerator = coarse_mttkrp(coarse_train, A, B, C, mode=2)
        denominator = C @ ((A.T @ A) * (B.T @ B)) + eps
        C = np.maximum(C * numerator / denominator, eps)

        A, B, C = normalize_cp_time(A, B, C)
        loss = coarse_loss(coarse_train, A, B, C)
        trace.append(
            {
                "iteration": iteration,
                "reconstruction_loss": loss,
                "normalized_loss": loss / initial if initial else np.nan,
                "loss_reduction_pct": base.safe_pct(initial - loss, initial),
            }
        )
    return CoarseModel(A, B, C, rank, iterations, value_scale, trace)


def forecast_coarse_time_factors(
    model: CoarseModel,
    periods: pd.DataFrame,
    train_periods: np.ndarray,
    feb_periods: np.ndarray,
    coarse_unit: str,
) -> np.ndarray:
    train_lookup = {int(period): local for local, period in enumerate(train_periods)}
    train_meta = periods[periods["coarse_index"].isin(train_periods)].copy()
    C_feb = np.zeros((len(feb_periods), model.rank), dtype=np.float32)
    if coarse_unit == "day":
        train_meta["weekday"] = pd.to_datetime(train_meta["period_start"]).dt.weekday
        weekday_means = {
            int(w): model.coarse_time[[train_lookup[int(p)] for p in group["coarse_index"]]].mean(axis=0)
            for w, group in train_meta.groupby("weekday")
        }
        global_mean = model.coarse_time.mean(axis=0)
        feb_meta = periods.set_index("coarse_index").loc[feb_periods]
        for pos, (_, row) in enumerate(feb_meta.iterrows()):
            weekday = int(pd.Timestamp(row["period_start"]).weekday())
            C_feb[pos] = weekday_means.get(weekday, global_mean)
    else:
        C_feb[:] = model.coarse_time.mean(axis=0)
    return np.maximum(C_feb, 1e-8)


def dense_coarse_prediction(model: CoarseModel, C_feb: np.ndarray, feb_valid_fraction: np.ndarray) -> np.ndarray:
    predictions = np.zeros((base.N_ZONES, base.N_ZONES, C_feb.shape[0]), dtype=np.float64)
    for pos in range(C_feb.shape[0]):
        pred = (model.pickup * C_feb[pos]) @ model.dropoff.T
        predictions[:, :, pos] = np.maximum(pred * model.value_scale * feb_valid_fraction[pos], 0.0)
    return predictions


def plot_line(df: pd.DataFrame, x: str, y: str, title: str, ylabel: str, path: Path, logy: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df[x], df[y], linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def export_fine_losses(model: base.CPModel, output_dir: Path) -> pd.DataFrame:
    trace = pd.DataFrame(model.outer_history)
    fine = trace[
        [
            "iteration",
            "raw_reconstruction_loss",
            "raw_spatial_regularization",
            "raw_temporal_regularization",
            "balanced_total_objective",
        ]
    ].rename(
        columns={
            "raw_spatial_regularization": "raw_spatial_regularization_loss",
            "raw_temporal_regularization": "raw_temporal_regularization_loss",
        }
    )
    fine["raw_total_loss"] = (
        fine["raw_reconstruction_loss"]
        + fine["raw_spatial_regularization_loss"]
        + fine["raw_temporal_regularization_loss"]
    )
    for raw_col, scaled_col in [
        ("raw_reconstruction_loss", "scaled_reconstruction_loss"),
        ("raw_spatial_regularization_loss", "scaled_spatial_regularization_loss"),
        ("raw_temporal_regularization_loss", "scaled_temporal_regularization_loss"),
        ("raw_total_loss", "scaled_total_loss"),
    ]:
        fine[scaled_col] = SCALE_TARGET * fine[raw_col] / (float(fine[raw_col].iloc[0]) + SCALE_EPS)
    fine.to_csv(output_dir / "fine_loss_trace.csv", index=False)
    plot_line(
        fine,
        "iteration",
        "scaled_reconstruction_loss",
        "Fine Scaled Tensor Completion Loss",
        "Scaled loss",
        output_dir / "fine_tensor_completion_reconstruction_loss.png",
    )
    plot_line(
        fine,
        "iteration",
        "scaled_spatial_regularization_loss",
        "Fine Scaled Spatial Regularization Loss",
        "Scaled loss",
        output_dir / "fine_spatial_regularization_loss.png",
    )
    plot_line(
        fine,
        "iteration",
        "scaled_temporal_regularization_loss",
        "Fine Scaled Temporal Regularization Loss",
        "Scaled loss",
        output_dir / "fine_temporal_regularization_loss.png",
    )
    plot_line(
        fine,
        "iteration",
        "scaled_total_loss",
        "Fine Scaled Total Loss",
        "Scaled loss",
        output_dir / "fine_total_scaled_loss.png",
    )
    return fine


def learn_hourly_proportions(
    train_sparse: base.SparseTensor,
    hours_per_period: int,
    smoothing_lambda: float,
    min_od_count: float,
    min_pickup_count: float,
    min_dropoff_count: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], dict[str, float]]:
    n_od = base.N_ZONES * base.N_ZONES
    tau = (train_sparse.time_index % hours_per_period).astype(np.int64)
    od = train_sparse.pickup * base.N_ZONES + train_sparse.dropoff
    values = train_sparse.values.astype(np.float64)
    od_counts = np.zeros((n_od, hours_per_period), dtype=np.float64)
    pickup_counts = np.zeros((base.N_ZONES, hours_per_period), dtype=np.float64)
    dropoff_counts = np.zeros((base.N_ZONES, hours_per_period), dtype=np.float64)
    global_counts = np.zeros(hours_per_period, dtype=np.float64)
    np.add.at(od_counts, (od, tau), values)
    np.add.at(pickup_counts, (train_sparse.pickup, tau), values)
    np.add.at(dropoff_counts, (train_sparse.dropoff, tau), values)
    np.add.at(global_counts, tau, values)

    if global_counts.sum() > 0:
        global_dist = global_counts / global_counts.sum()
    else:
        global_dist = np.full(hours_per_period, 1.0 / hours_per_period)

    proportions = np.zeros((n_od, hours_per_period), dtype=np.float64)
    fallback_code = np.zeros(n_od, dtype=np.int8)
    counts = {"od_specific": 0, "pickup_fallback": 0, "dropoff_fallback": 0, "global_fallback": 0}
    od_total = od_counts.sum(axis=1)
    pickup_total = pickup_counts.sum(axis=1)
    dropoff_total = dropoff_counts.sum(axis=1)
    for od_idx in range(n_od):
        p = od_idx // base.N_ZONES
        d = od_idx % base.N_ZONES
        if od_total[od_idx] >= min_od_count:
            raw = od_counts[od_idx]
            fallback_code[od_idx] = 0
            counts["od_specific"] += 1
        elif pickup_total[p] >= min_pickup_count:
            raw = pickup_counts[p]
            fallback_code[od_idx] = 1
            counts["pickup_fallback"] += 1
        elif dropoff_total[d] >= min_dropoff_count:
            raw = dropoff_counts[d]
            fallback_code[od_idx] = 2
            counts["dropoff_fallback"] += 1
        else:
            raw = np.zeros(hours_per_period, dtype=np.float64)
            fallback_code[od_idx] = 3
            counts["global_fallback"] += 1
        smoothed = raw + smoothing_lambda * global_dist
        denom = smoothed.sum()
        proportions[od_idx] = smoothed / denom if denom > 0 else global_dist
    diagnostics = {
        "max_probability_sum_error": float(np.max(np.abs(proportions.sum(axis=1) - 1.0))),
        "has_nan_probability": bool(np.isnan(proportions).any()),
        "has_inf_probability": bool(np.isinf(proportions).any()),
        "has_negative_probability": bool((proportions < 0).any()),
    }
    return proportions, fallback_code, counts, diagnostics


def disaggregate_february(
    coarse_pred: np.ndarray,
    feb_periods: np.ndarray,
    hourly_map: pd.DataFrame,
    periods: pd.DataFrame,
    proportions: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, float]]:
    feb_hours = hourly_map[hourly_map["is_february_hour"]].copy()
    feb_hours = feb_hours.sort_values("time_index")
    hourly_pred = np.zeros((base.N_ZONES, base.N_ZONES, len(feb_hours)), dtype=np.float64)
    rows = []
    coarse_totals = []
    hourly_totals = []
    period_to_pos = {int(period): pos for pos, period in enumerate(feb_periods)}
    for period, group in feb_hours.groupby("coarse_index", sort=True):
        if int(period) not in period_to_pos:
            continue
        pos = period_to_pos[int(period)]
        taus = group["hour_in_coarse"].to_numpy(np.int64)
        hour_positions = group.index.to_numpy()
        local_positions = feb_hours.index.get_indexer(hour_positions)
        coarse_slice = coarse_pred[:, :, pos]
        p_subset = proportions[:, taus].astype(np.float64)
        denom = p_subset.sum(axis=1)
        denom[denom <= 0] = 1.0
        p_subset = p_subset / denom[:, None]
        for tau_pos, local in enumerate(local_positions):
            hourly_pred[:, :, local] = (coarse_slice.reshape(-1) * p_subset[:, tau_pos]).reshape(
                base.N_ZONES, base.N_ZONES
            )
        coarse_total = float(coarse_slice.sum())
        hourly_total = float(hourly_pred[:, :, local_positions].sum())
        coarse_totals.append(coarse_total)
        hourly_totals.append(hourly_total)
        rows.append(
            {
                "coarse_index": int(period),
                "february_hours": int(len(group)),
                "coarse_predicted_total": coarse_total,
                "disaggregated_hourly_total": hourly_total,
                "absolute_error": abs(hourly_total - coarse_total),
            }
        )
    diagnostics_df = pd.DataFrame(rows)
    validation = {
        "has_negative_hourly_prediction": bool((hourly_pred < 0).any()),
        "has_nan_hourly_prediction": bool(np.isnan(hourly_pred).any()),
        "has_inf_hourly_prediction": bool(np.isinf(hourly_pred).any()),
        "max_coarse_to_fine_reconstruction_error": float(diagnostics_df["absolute_error"].max())
        if not diagnostics_df.empty
        else np.nan,
        "february_disaggregated_total": float(hourly_pred.sum()),
        "february_coarse_total": float(coarse_pred.sum()),
        "february_total_error": float(abs(hourly_pred.sum() - coarse_pred.sum())),
        "february_hours_expected": int(base.FEBRUARY_TIME.size),
        "february_hours_found": int(len(feb_hours)),
        "all_february_hours_present": bool(len(feb_hours) == base.FEBRUARY_TIME.size),
        "od_probability_vectors_estimated": int(proportions.shape[0]),
        "od_probability_vectors_expected": int(base.N_ZONES * base.N_ZONES),
        "all_od_pairs_have_distribution": bool(proportions.shape[0] == base.N_ZONES * base.N_ZONES),
    }
    return hourly_pred, diagnostics_df, validation


def plot_disaggregation_validation(diagnostics: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(diagnostics["coarse_index"], diagnostics["coarse_predicted_total"], label="Coarse total")
    ax.plot(
        diagnostics["coarse_index"],
        diagnostics["disaggregated_hourly_total"],
        linestyle="--",
        label="Hourly sum",
    )
    ax.set_title("Disaggregation validation: coarse total vs hourly sum")
    ax.set_xlabel("Coarse period index")
    ax.set_ylabel("Trips")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "disaggregation_validation_coarse_vs_hourly_sum.png", dpi=200)
    plt.close(fig)


def main() -> None:
    start = time.perf_counter()
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    parquet_paths = base.resolve_parquet_paths(args.data_dir)
    raw_months = {
        month: base.load_month_dataframe(parquet_paths[month])
        for month in ["2024-12", "2025-01", "2025-02"]
    }
    tensors = {
        month: base.construct_month_sparse(month, raw_months[month][0], raw_months[month][1])
        for month in ["2024-12", "2025-01", "2025-02"]
    }
    continuous = base.concatenate_sparse([tensors[m] for m in ["2024-12", "2025-01", "2025-02"]])
    train_sparse = base.subset_sparse_time(
        base.concatenate_sparse([tensors[m] for m in ["2024-12", "2025-01"]]),
        base.TRAINING_TIME,
    )
    february = tensors["2025-02"]

    hourly_map, periods = build_coarse_period_mapping(args.coarse_unit)
    hourly_map.to_csv(output_dir / "timestamp_to_coarse_index_mapping.csv", index=False)
    periods.to_csv(output_dir / "coarse_period_diagnostics.csv", index=False)
    hours_per_period = coarse_hours(args.coarse_unit)
    coarse = aggregate_to_coarse(continuous, hourly_map, len(periods))
    np.savez_compressed(
        output_dir / "coarse_tensor.npz",
        pickup=coarse.pickup,
        dropoff=coarse.dropoff,
        coarse_index=coarse.coarse_index,
        values=coarse.values,
        shape=np.array(coarse.shape, dtype=np.int64),
        coarse_unit=args.coarse_unit,
        hours_per_period=hours_per_period,
    )

    train_periods = periods[periods["period_type"] == "training"]["coarse_index"].to_numpy(np.int64)
    feb_periods = periods[periods["february_hours"] > 0]["coarse_index"].to_numpy(np.int64)
    coarse_train, coarse_meta = subset_coarse_training(coarse, train_periods)
    coarse_model = fit_coarse_cp(
        coarse_train, args.rank, args.iterations, args.seed, coarse_meta["value_scale"]
    )
    coarse_trace = pd.DataFrame(coarse_model.loss_trace)
    coarse_trace.to_csv(output_dir / "coarse_tensor_completion_loss_trace.csv", index=False)
    np.savez_compressed(
        output_dir / "coarse_trained_factors.npz",
        pickup_factor=coarse_model.pickup,
        dropoff_factor=coarse_model.dropoff,
        coarse_time_factor=coarse_model.coarse_time,
        rank=args.rank,
        iterations=args.iterations,
        value_scale=coarse_model.value_scale,
        train_periods=train_periods,
    )
    plot_line(
        coarse_trace,
        "iteration",
        "reconstruction_loss",
        "Coarse Tensor Completion Loss",
        "Reconstruction loss",
        output_dir / "coarse_tensor_completion_loss.png",
        logy=True,
    )
    C_feb = forecast_coarse_time_factors(coarse_model, periods, train_periods, feb_periods, args.coarse_unit)
    feb_valid_fraction = (
        periods.set_index("coarse_index").loc[feb_periods, "february_hours"].to_numpy(np.float64)
        / hours_per_period
    )
    coarse_pred = dense_coarse_prediction(coarse_model, C_feb, feb_valid_fraction)
    np.savez_compressed(
        output_dir / "coarse_counterfactual_february.npz",
        coarse_prediction=coarse_pred,
        february_coarse_indices=feb_periods,
        coarse_time_factors=C_feb,
        feb_valid_fraction=feb_valid_fraction,
    )

    fine_train = base.build_training_tensor(train_sparse)
    fine_model = base.fit_nonnegative_cp(
        train=fine_train,
        rank=args.rank,
        iterations=args.iterations,
        lambda_reg=0.0,
        gamma=0.0,
        spatial_regularization_enabled=True,
        temporal_regularization_enabled=True,
        temporal_lag_order=args.temporal_lag_order,
        differencing_lag=args.differencing_lag,
        temporal_ridge=args.temporal_ridge,
        alpha_rec=args.alpha_rec,
        alpha_spatial=args.alpha_spatial,
        alpha_temporal=args.alpha_temporal,
        seed=args.seed,
        forecast_method=args.forecast_method,
    )
    np.savez_compressed(
        output_dir / "fine_trained_factors.npz",
        pickup_factor=fine_model.pickup,
        dropoff_factor=fine_model.dropoff,
        time_factor=fine_model.time_factor,
        rank=args.rank,
        iterations=args.iterations,
        tensor_shape=np.array(base.TENSOR_SHAPE, dtype=np.int64),
        inner_loop_tensor_factor_updates=args.iterations * 3,
        alpha_rec=args.alpha_rec,
        alpha_spatial=args.alpha_spatial,
        alpha_temporal=args.alpha_temporal,
        reconstruction_scale=fine_model.loss_scales.reconstruction,
        spatial_scale=fine_model.loss_scales.spatial,
        temporal_scale=fine_model.loss_scales.temporal,
        spatial_regularization_enabled=True,
        temporal_regularization_enabled=True,
        temporal_lag_order=args.temporal_lag_order,
        differencing_lag=args.differencing_lag,
    )
    fine_loss = export_fine_losses(fine_model, output_dir)

    proportions, fallback_code, fallback_counts, prob_diag = learn_hourly_proportions(
        train_sparse,
        hours_per_period,
        args.smoothing_lambda,
        args.min_od_count,
        args.min_pickup_count,
        args.min_dropoff_count,
    )
    np.savez_compressed(
        output_dir / "learned_hourly_proportions.npz",
        proportions=proportions,
        fallback_code=fallback_code,
        coarse_unit=args.coarse_unit,
        hours_per_period=hours_per_period,
    )
    hourly_pred, disagg_df, disagg_validation = disaggregate_february(
        coarse_pred, feb_periods, hourly_map, periods, proportions
    )
    feb_hour_indices = hourly_map[hourly_map["is_february_hour"]]["time_index"].to_numpy(np.int64)
    np.savez_compressed(
        output_dir / "disaggregated_hourly_counterfactual_february.npz",
        hourly_prediction=hourly_pred,
        february_time_indices=feb_hour_indices,
        february_coarse_indices=feb_periods,
    )
    diagnostics = {
        **fallback_counts,
        **prob_diag,
        **disagg_validation,
        "smoothing_lambda": args.smoothing_lambda,
        "min_od_count": args.min_od_count,
        "min_pickup_count": args.min_pickup_count,
        "min_dropoff_count": args.min_dropoff_count,
    }
    diagnostics_df = disagg_df.copy()
    diagnostics_df.to_csv(output_dir / "disaggregation_diagnostics.csv", index=False)
    pd.DataFrame([diagnostics]).to_csv(output_dir / "disaggregation_validation_summary.csv", index=False)
    plot_disaggregation_validation(disagg_df, output_dir)

    predicted_total = float(hourly_pred.sum())
    observed_total = february.total_trips
    difference = predicted_total - observed_total
    percent_difference = base.safe_pct(difference, observed_total)
    complete_periods = int(periods["complete_period"].sum())
    incomplete_periods = int((~periods["complete_period"]).sum())
    summary = {
        "coarse_tensor_shape": str(coarse.shape),
        "fine_tensor_shape": str(base.TENSOR_SHAPE),
        "coarse_unit": args.coarse_unit,
        "number_of_coarse_periods": int(len(periods)),
        "number_of_complete_coarse_periods": complete_periods,
        "number_of_incomplete_coarse_periods": incomplete_periods,
        "incomplete_periods_handled": incomplete_periods > 0,
        "number_of_fine_hourly_steps": base.N_TIME,
        "hours_per_coarse_period": hours_per_period,
        "od_specific_distribution_count": fallback_counts["od_specific"],
        "pickup_fallback_distribution_count": fallback_counts["pickup_fallback"],
        "dropoff_fallback_distribution_count": fallback_counts["dropoff_fallback"],
        "global_fallback_distribution_count": fallback_counts["global_fallback"],
        "maximum_probability_sum_error": diagnostics["max_probability_sum_error"],
        "maximum_coarse_to_fine_reconstruction_error": diagnostics[
            "max_coarse_to_fine_reconstruction_error"
        ],
        "predicted_february_without_congestion_pricing": predicted_total,
        "observed_february_with_congestion_pricing": observed_total,
        "difference_predicted_minus_observed": difference,
        "percent_difference": percent_difference,
        "rank": args.rank,
        "outer_loop_iterations": args.iterations,
        "inner_loop_tensor_factor_updates": args.iterations * 3,
        "fine_initial_balanced_objective": float(fine_loss["balanced_total_objective"].iloc[0]),
        "fine_final_balanced_objective": float(fine_loss["balanced_total_objective"].iloc[-1]),
        "script_runtime_seconds": time.perf_counter() - start,
    }
    stage_diagnostics = {
        "coarse_used_full_prepolicy_data": True,
        "coarse_used_sampled_subset": False,
        "coarse_rank": args.rank,
        "coarse_outer_iterations_requested": args.iterations,
        "coarse_outer_iterations_completed": int(coarse_trace["iteration"].max()),
        "coarse_trace_rows": int(len(coarse_trace)),
        "coarse_early_stopping_used": False,
        "coarse_final_factors_saved": True,
        "fine_used_full_hourly_tensor": True,
        "fine_tensor_shape": str(base.TENSOR_SHAPE),
        "fine_rank": args.rank,
        "fine_outer_iterations_requested": args.iterations,
        "fine_outer_iterations_completed": int(fine_loss["iteration"].max()),
        "fine_trace_rows": int(len(fine_loss)),
        "fine_early_stopping_used": False,
        "fine_inner_loop_tensor_factor_updates": args.iterations * 3,
        "fine_final_factors_saved": True,
        "spatial_regularization_enabled": True,
        "temporal_regularization_enabled": True,
        "fine_forecast_method": args.forecast_method,
        "scaled_losses_recorded": all(
            col in fine_loss.columns
            for col in [
                "scaled_reconstruction_loss",
                "scaled_spatial_regularization_loss",
                "scaled_temporal_regularization_loss",
                "scaled_total_loss",
            ]
        ),
        "distribution_used_prepolicy_only": True,
        "distribution_used_february_observed_data": False,
        "probability_vectors_sum_to_one": diagnostics["max_probability_sum_error"] <= 1e-5,
        "hourly_totals_match_coarse_totals": diagnostics["max_coarse_to_fine_reconstruction_error"]
        <= 1e-1,
        "february_total_error": diagnostics["february_total_error"],
        "all_february_hours_present": diagnostics["all_february_hours_present"],
        "february_hours_expected": diagnostics["february_hours_expected"],
        "february_hours_found": diagnostics["february_hours_found"],
        "all_od_pairs_have_distribution": diagnostics["all_od_pairs_have_distribution"],
        "od_probability_vectors_expected": diagnostics["od_probability_vectors_expected"],
        "od_probability_vectors_estimated": diagnostics["od_probability_vectors_estimated"],
    }
    pd.DataFrame([stage_diagnostics]).to_csv(output_dir / "stage_training_diagnostics.csv", index=False)
    pd.DataFrame([summary]).to_csv(output_dir / "AIII_final_report.csv", index=False)
    lines = [f"{key}: {value}" for key, value in summary.items()]
    (output_dir / "AIII_final_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(pd.DataFrame([summary]).to_string(index=False))


if __name__ == "__main__":
    main()
