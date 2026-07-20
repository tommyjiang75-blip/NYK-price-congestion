#!/usr/bin/env python3
"""
Continuous-time NYC congestion-pricing tensor completion for one CP rank.

Correct tensor design:
    pickup TLC LocationID x dropoff TLC LocationID x continuous chronological hour

Continuous time range:
    2024-12-01 00:00 through 2025-02-28 23:00

Tensor shape:
    265 x 265 x 2160

Counterfactual design:
    Train nonnegative CP models only on observations before congestion
    pricing began at 2025-01-05 00:00. Predict February 2025 without
    congestion pricing by forecasting the temporal factor beyond that cutoff.

Run one rank at a time:
    python scripts/nyc_congestion_pricing_continuous_time_tensor_completion.py \
      --data-dir ~/Downloads \
      --rank 12 \
      --output-dir outputs/continuous_time_rank12_only
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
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


MONTH_FILES = {
    "2024-12": "yellow_tripdata_2024-12.parquet",
    "2025-01": "yellow_tripdata_2025-01.parquet",
    "2025-02": "yellow_tripdata_2025-02.parquet",
}

MONTH_STARTS = {
    "2024-12": pd.Timestamp("2024-12-01 00:00:00"),
    "2025-01": pd.Timestamp("2025-01-01 00:00:00"),
    "2025-02": pd.Timestamp("2025-02-01 00:00:00"),
}

MONTH_HOURS = {
    "2024-12": 31 * 24,
    "2025-01": 31 * 24,
    "2025-02": 28 * 24,
}

TENSOR_START = pd.Timestamp("2024-12-01 00:00:00")
TENSOR_END_EXCLUSIVE = pd.Timestamp("2025-03-01 00:00:00")
N_ZONES = 265
N_TIME = 2160
TENSOR_SHAPE = (N_ZONES, N_ZONES, N_TIME)
DECEMBER_TIME = np.arange(0, 744, dtype=np.int64)
JANUARY_TIME = np.arange(744, 1488, dtype=np.int64)
POLICY_START = pd.Timestamp("2025-01-05 00:00:00")
POLICY_START_INDEX = int((POLICY_START - TENSOR_START).total_seconds() // 3600)
TRAINING_TIME = np.arange(0, POLICY_START_INDEX, dtype=np.int64)
FORECAST_TIME = np.arange(POLICY_START_INDEX, N_TIME, dtype=np.int64)
FEBRUARY_TIME = np.arange(1488, 2160, dtype=np.int64)
FEBRUARY_START_INDEX = int(FEBRUARY_TIME.min())

TRAINING_PERIOD = "December 1, 2024 through January 4, 2025 (pre-policy only)"
PREDICTION_PERIOD = "February 2025"

REQUIRED_COLUMNS = ["tpep_pickup_datetime", "PULocationID", "DOLocationID"]

CRZ_LOCATION_IDS = np.array(
    [
        4,
        12,
        13,
        45,
        48,
        50,
        68,
        79,
        87,
        88,
        90,
        100,
        107,
        113,
        114,
        125,
        137,
        144,
        148,
        158,
        161,
        162,
        163,
        164,
        170,
        186,
        209,
        211,
        224,
        229,
        230,
        231,
        232,
        233,
        234,
        246,
        249,
        261,
    ],
    dtype=np.int64,
)
CRZ_LOCATION_SET = set(int(x) for x in CRZ_LOCATION_IDS)
OUTSIDE_LOCATION_IDS = np.array(
    [x for x in np.arange(1, N_ZONES + 1) if int(x) not in CRZ_LOCATION_SET],
    dtype=np.int64,
)

BLOCKS = {
    "A": {
        "label": "Inside -> Inside",
        "pickup_ids": CRZ_LOCATION_IDS,
        "dropoff_ids": CRZ_LOCATION_IDS,
    },
    "B": {
        "label": "Outside -> Inside",
        "pickup_ids": OUTSIDE_LOCATION_IDS,
        "dropoff_ids": CRZ_LOCATION_IDS,
    },
    "C": {
        "label": "Inside -> Outside",
        "pickup_ids": CRZ_LOCATION_IDS,
        "dropoff_ids": OUTSIDE_LOCATION_IDS,
    },
    "D": {
        "label": "Outside -> Outside",
        "pickup_ids": OUTSIDE_LOCATION_IDS,
        "dropoff_ids": OUTSIDE_LOCATION_IDS,
    },
}

BLOCK_COLORS = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c", "D": "#7f7f7f"}


@dataclass
class SparseTensor:
    pickup: np.ndarray
    dropoff: np.ndarray
    time_index: np.ndarray
    values: np.ndarray
    raw_rows: int
    valid_rows: int
    dropped_rows: int

    @property
    def nnz(self) -> int:
        return int(len(self.values))

    @property
    def total_trips(self) -> float:
        return float(self.values.sum())


@dataclass
class TrainingTensor:
    pickup: np.ndarray
    dropoff: np.ndarray
    time_index: np.ndarray
    values: np.ndarray
    shape: tuple[int, int, int]
    value_scale: float


@dataclass
class SpatialGraph:
    adjacency: np.ndarray
    degree: np.ndarray


@dataclass
class TemporalAR:
    coefficients: np.ndarray
    lag_order: int
    differencing_lag: int


@dataclass
class LossComponents:
    total: float
    raw_reconstruction: float
    raw_spatial: float
    raw_temporal: float
    normalized_reconstruction: float
    normalized_spatial: float
    normalized_temporal: float


@dataclass
class LossScales:
    reconstruction: float
    spatial: float
    temporal: float


@dataclass
class CPModel:
    pickup: np.ndarray
    dropoff: np.ndarray
    time_factor: np.ndarray
    rank: int
    iterations: int
    gamma: float
    spatial_regularization_enabled: bool
    temporal_regularization_enabled: bool
    temporal_lag_order: int
    differencing_lag: int
    alpha_rec: float
    alpha_spatial: float
    alpha_temporal: float
    loss_scales: LossScales
    lambda_reg: float
    initial_objective: float
    final_objective: float
    objective_reduction_pct: float
    initial_losses: LossComponents
    final_losses: LossComponents
    outer_history: list[dict]
    inner_history: list[dict]
    runtime: dict


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Continuous-time Dec-Feb NYC congestion-pricing tensor completion for one rank."
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--rank", type=int, choices=[12, 48], default=12)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--lambda-reg", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.0)
    parser.add_argument("--enable-spatial-regularization", action="store_true")
    parser.add_argument("--enable-temporal-regularization", action="store_true")
    parser.add_argument("--temporal-lag-order", type=int, default=3)
    parser.add_argument("--differencing-lag", type=int, default=24)
    parser.add_argument("--temporal-ridge", type=float, default=1e-3)
    parser.add_argument(
        "--forecast-method",
        choices=("hour-of-week", "var"),
        default="hour-of-week",
        help="How to extrapolate time factors beyond the policy cutoff.",
    )
    parser.add_argument("--alpha-rec", type=float, default=1.0)
    parser.add_argument("--alpha-spatial", type=float, default=1e-4)
    parser.add_argument("--alpha-temporal", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.output_dir is None:
        method = args.forecast_method.replace("-", "_")
        args.output_dir = (
            script_dir.parent / "outputs" / f"audited_prepolicy_rank{args.rank}_{method}"
        )
    return args


def safe_pct(numer: float, denom: float) -> float:
    return 100.0 * numer / denom if denom else np.nan


def candidate_data_dirs(data_dir: Path | None) -> list[Path]:
    script_dir = Path(__file__).resolve().parent
    candidates = []
    if data_dir is not None:
        candidates.append(data_dir.expanduser())
    candidates.extend([script_dir, Path.cwd(), Path.home() / "Downloads"])
    result = []
    seen = set()
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            result.append(resolved)
    return result


def resolve_parquet_paths(data_dir: Path | None) -> dict[str, Path]:
    paths = {}
    missing = []
    search_dirs = candidate_data_dirs(data_dir)
    for month, filename in MONTH_FILES.items():
        found = None
        for directory in search_dirs:
            candidate = directory / filename
            if candidate.exists():
                found = candidate
                break
        if found is None:
            missing.append(filename)
        else:
            paths[month] = found
    if missing:
        raise FileNotFoundError(
            "Missing parquet files:\n"
            + "\n".join("  - " + item for item in missing)
            + "\nSearched:\n"
            + "\n".join("  - " + str(path) for path in search_dirs)
        )
    return paths


def load_month_dataframe(parquet_path: Path) -> tuple[pd.DataFrame, int]:
    df = pd.read_parquet(parquet_path, columns=REQUIRED_COLUMNS)
    return df, len(df)


def construct_month_sparse(month: str, df: pd.DataFrame, raw_rows: int) -> SparseTensor:
    clean = df.copy()
    clean["pickup_datetime"] = pd.to_datetime(
        clean["tpep_pickup_datetime"], errors="coerce"
    )
    clean["PULocationID"] = pd.to_numeric(clean["PULocationID"], errors="coerce")
    clean["DOLocationID"] = pd.to_numeric(clean["DOLocationID"], errors="coerce")
    clean = clean.dropna(subset=["pickup_datetime", "PULocationID", "DOLocationID"])
    start = MONTH_STARTS[month]
    end = start + pd.Timedelta(hours=MONTH_HOURS[month])
    clean = clean[
        (clean["pickup_datetime"] >= start) & (clean["pickup_datetime"] < end)
    ].copy()
    clean["PULocationID"] = clean["PULocationID"].astype(int)
    clean["DOLocationID"] = clean["DOLocationID"].astype(int)
    clean = clean[
        clean["PULocationID"].between(1, N_ZONES)
        & clean["DOLocationID"].between(1, N_ZONES)
    ].copy()
    clean["time_index"] = (
        (clean["pickup_datetime"] - TENSOR_START).dt.total_seconds() // 3600
    ).astype(np.int64)
    clean = clean[clean["time_index"].between(0, N_TIME - 1)].copy()

    grouped = (
        clean.groupby(["PULocationID", "DOLocationID", "time_index"], observed=True)
        .size()
        .reset_index(name="trip_count")
    )
    return SparseTensor(
        pickup=grouped["PULocationID"].to_numpy(np.int64) - 1,
        dropoff=grouped["DOLocationID"].to_numpy(np.int64) - 1,
        time_index=grouped["time_index"].to_numpy(np.int64),
        values=grouped["trip_count"].to_numpy(np.float32),
        raw_rows=raw_rows,
        valid_rows=len(clean),
        dropped_rows=raw_rows - len(clean),
    )


def concatenate_sparse(parts: list[SparseTensor]) -> SparseTensor:
    return SparseTensor(
        pickup=np.concatenate([part.pickup for part in parts]).astype(np.int64),
        dropoff=np.concatenate([part.dropoff for part in parts]).astype(np.int64),
        time_index=np.concatenate([part.time_index for part in parts]).astype(np.int64),
        values=np.concatenate([part.values for part in parts]).astype(np.float32),
        raw_rows=sum(part.raw_rows for part in parts),
        valid_rows=sum(part.valid_rows for part in parts),
        dropped_rows=sum(part.dropped_rows for part in parts),
    )


def subset_sparse_time(tensor: SparseTensor, time_indices: np.ndarray) -> SparseTensor:
    """Select sparse entries by chronological time index."""
    mask = np.isin(tensor.time_index, time_indices)
    return SparseTensor(
        pickup=tensor.pickup[mask].astype(np.int64),
        dropoff=tensor.dropoff[mask].astype(np.int64),
        time_index=tensor.time_index[mask].astype(np.int64),
        values=tensor.values[mask].astype(np.float32),
        raw_rows=tensor.raw_rows,
        valid_rows=int(tensor.values[mask].sum()),
        dropped_rows=tensor.dropped_rows,
    )


def build_training_tensor(training_sparse: SparseTensor) -> TrainingTensor:
    mask = np.isin(training_sparse.time_index, TRAINING_TIME)
    values = training_sparse.values[mask].astype(np.float32)
    positive = values[values > 0]
    scale = float(np.percentile(positive, 99)) if positive.size else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return TrainingTensor(
        pickup=training_sparse.pickup[mask].astype(np.int64),
        dropoff=training_sparse.dropoff[mask].astype(np.int64),
        time_index=training_sparse.time_index[mask].astype(np.int64),
        values=(values / scale).astype(np.float32),
        shape=TENSOR_SHAPE,
        value_scale=scale,
    )


def block_masks(tensor: SparseTensor) -> dict[str, np.ndarray]:
    pickup_inside = np.isin(tensor.pickup + 1, CRZ_LOCATION_IDS)
    dropoff_inside = np.isin(tensor.dropoff + 1, CRZ_LOCATION_IDS)
    return {
        "A": pickup_inside & dropoff_inside,
        "B": ~pickup_inside & dropoff_inside,
        "C": pickup_inside & ~dropoff_inside,
        "D": ~pickup_inside & ~dropoff_inside,
    }


def normalize_cp(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, time_indices: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eps = 1e-10
    C_norm_source = C if time_indices is None else C[time_indices]
    for r in range(A.shape[1]):
        a_norm = max(float(np.linalg.norm(A[:, r])), eps)
        b_norm = max(float(np.linalg.norm(B[:, r])), eps)
        c_norm = max(float(np.linalg.norm(C_norm_source[:, r])), eps)
        scale = (a_norm * b_norm * c_norm) ** (1.0 / 3.0)
        A[:, r] *= scale / a_norm
        B[:, r] *= scale / b_norm
        C[:, r] *= scale / c_norm
    return A, B, C


def cp_squared_norm(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> float:
    gram = (A.T @ A) * (B.T @ B) * (C.T @ C)
    return float(np.sum(gram))


def sparse_prediction_values(
    pickup: np.ndarray,
    dropoff: np.ndarray,
    time_index: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    result = np.zeros(len(pickup), dtype=np.float64)
    for r in range(A.shape[1]):
        result += A[pickup, r] * B[dropoff, r] * C[time_index, r]
    return result * scale


def build_spatial_graph(train: TrainingTensor) -> SpatialGraph:
    adjacency = np.zeros((N_ZONES, N_ZONES), dtype=np.float64)
    adjacency[train.pickup, train.dropoff] = 1.0
    adjacency[train.dropoff, train.pickup] = 1.0
    np.fill_diagonal(adjacency, 0.0)
    degree = adjacency.sum(axis=1)
    positive = degree > 0
    scale = np.ones_like(degree)
    scale[positive] = 1.0 / np.sqrt(degree[positive])
    adjacency = adjacency * scale[:, None] * scale[None, :]
    degree = adjacency.sum(axis=1)
    return SpatialGraph(adjacency=adjacency, degree=degree)


def spatial_raw_loss(A: np.ndarray, B: np.ndarray, graph: SpatialGraph | None) -> float:
    if graph is None:
        return 0.0
    # Spatial regularization enforces smooth latent features across connected
    # pickup/dropoff zones through a graph Laplacian penalty.
    loss_a = float(np.sum(graph.degree[:, None] * A * A) - np.sum(A * (graph.adjacency @ A)))
    loss_b = float(np.sum(graph.degree[:, None] * B * B) - np.sum(B * (graph.adjacency @ B)))
    return max(loss_a + loss_b, 0.0)


def estimate_temporal_ar(
    C: np.ndarray,
    lag_order: int,
    differencing_lag: int,
    fit_end: int,
    ridge: float,
) -> TemporalAR:
    rank = C.shape[1]
    coefficients = np.zeros((lag_order, rank, rank), dtype=np.float64)
    if lag_order <= 0 or differencing_lag <= 0:
        return TemporalAR(coefficients, lag_order, differencing_lag)

    z = C.astype(np.float64).copy()
    z[differencing_lag:] = z[differencing_lag:] - z[:-differencing_lag]
    start = differencing_lag + lag_order
    end = min(fit_end, C.shape[0])
    if end <= start:
        return TemporalAR(coefficients, lag_order, differencing_lag)

    design = []
    target = []
    for t in range(start, end):
        design.append(np.concatenate([z[t - k] for k in range(1, lag_order + 1)]))
        target.append(z[t])
    H = np.asarray(design, dtype=np.float64)
    Y = np.asarray(target, dtype=np.float64)
    lhs = H.T @ H + ridge * np.eye(H.shape[1], dtype=np.float64)
    beta = np.linalg.solve(lhs, H.T @ Y)
    for k in range(lag_order):
        coefficients[k] = beta[k * rank : (k + 1) * rank]
    return TemporalAR(coefficients, lag_order, differencing_lag)


def temporal_raw_loss_and_half_gradient(
    C: np.ndarray,
    temporal: TemporalAR | None,
    apply_end: int | None = None,
    compute_gradient: bool = False,
) -> tuple[float, np.ndarray | None]:
    if temporal is None or temporal.lag_order <= 0 or temporal.differencing_lag <= 0:
        return 0.0, np.zeros_like(C, dtype=np.float64) if compute_gradient else None

    # Temporal regularization enforces autoregressive structure across time by
    # penalizing deviations from a VAR model on differenced temporal factors.
    lag_order = temporal.lag_order
    differencing_lag = temporal.differencing_lag
    end = C.shape[0] if apply_end is None else min(apply_end, C.shape[0])
    start = differencing_lag + lag_order
    if end <= start:
        return 0.0, np.zeros_like(C, dtype=np.float64) if compute_gradient else None

    z = C.astype(np.float64).copy()
    z[differencing_lag:] = z[differencing_lag:] - z[:-differencing_lag]
    grad_z = np.zeros_like(z, dtype=np.float64) if compute_gradient else None
    raw_loss = 0.0
    for t in range(start, end):
        fitted = np.zeros(C.shape[1], dtype=np.float64)
        for k in range(1, lag_order + 1):
            fitted += z[t - k] @ temporal.coefficients[k - 1]
        residual = z[t] - fitted
        raw_loss += float(np.dot(residual, residual))
        if compute_gradient:
            grad_z[t] += residual
            for k in range(1, lag_order + 1):
                grad_z[t - k] -= residual @ temporal.coefficients[k - 1].T

    if not compute_gradient:
        return raw_loss, None

    grad = np.zeros_like(C, dtype=np.float64)
    grad[differencing_lag:] += grad_z[differencing_lag:]
    grad[:-differencing_lag] -= grad_z[differencing_lag:]
    return raw_loss, grad


def forecast_temporal_factor(
    C: np.ndarray,
    lag_order: int,
    differencing_lag: int,
    fit_end: int,
    forecast_end: int,
    ridge: float,
) -> np.ndarray:
    forecast = C.astype(np.float64).copy()
    if lag_order <= 0 or differencing_lag <= 0 or fit_end >= forecast_end:
        return forecast

    temporal = estimate_temporal_ar(forecast, lag_order, differencing_lag, fit_end, ridge)

    for t in range(fit_end, min(forecast_end, forecast.shape[0])):
        delta = np.zeros(forecast.shape[1], dtype=np.float64)
        for k in range(1, lag_order + 1):
            lag_t = t - k
            diff_t = lag_t - differencing_lag
            if diff_t < 0:
                continue
            lag_delta = forecast[lag_t] - forecast[diff_t]
            delta += lag_delta @ temporal.coefficients[k - 1]
        base_t = t - differencing_lag
        forecast[t] = np.maximum(forecast[base_t] + delta, 1e-8)
    return forecast.astype(C.dtype, copy=False)


def forecast_hour_of_week_factor(
    C: np.ndarray, fit_end: int, forecast_end: int
) -> np.ndarray:
    """Forecast with pre-policy means for matching weekday/hour cells."""
    forecast = C.astype(np.float64).copy()
    timestamps = pd.date_range(TENSOR_START, periods=C.shape[0], freq="h")
    row_indices = np.arange(C.shape[0])
    train_codes = (
        timestamps[:fit_end].dayofweek.to_numpy() * 24
        + timestamps[:fit_end].hour.to_numpy()
    )
    all_codes = timestamps.dayofweek.to_numpy() * 24 + timestamps.hour.to_numpy()
    global_mean = np.maximum(forecast[:fit_end].mean(axis=0), 1e-8)
    for code in range(7 * 24):
        training_rows = np.flatnonzero(train_codes == code)
        profile = (
            forecast[training_rows].mean(axis=0)
            if training_rows.size
            else global_mean
        )
        target_rows = np.flatnonzero(
            (all_codes == code)
            & (row_indices >= fit_end)
            & (row_indices < forecast_end)
        )
        forecast[target_rows] = np.maximum(profile, 1e-8)
    return forecast.astype(C.dtype, copy=False)


def forecast_time_factor(
    C: np.ndarray,
    method: str,
    lag_order: int,
    differencing_lag: int,
    fit_end: int,
    forecast_end: int,
    ridge: float,
) -> np.ndarray:
    if method == "hour-of-week":
        return forecast_hour_of_week_factor(C, fit_end, forecast_end)
    if method == "var":
        return forecast_temporal_factor(
            C, lag_order, differencing_lag, fit_end, forecast_end, ridge
        )
    raise ValueError(f"Unknown forecast method: {method}")


def raw_loss_values(
    train: TrainingTensor,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    spatial_graph: SpatialGraph | None,
    spatial_enabled: bool,
    temporal_enabled: bool,
    temporal_lag_order: int,
    differencing_lag: int,
    temporal_ridge: float,
) -> tuple[float, float, float]:
    pred = sparse_prediction_values(train.pickup, train.dropoff, train.time_index, A, B, C)
    x = train.values.astype(np.float64)
    raw_reconstruction = 0.5 * (
        float(np.dot(x, x))
        - 2.0 * float(np.dot(x, pred))
        + cp_squared_norm(A, B, C[TRAINING_TIME])
    )
    raw_spatial = spatial_raw_loss(A, B, spatial_graph) if spatial_enabled else 0.0
    raw_temporal = 0.0
    if temporal_enabled:
        temporal = estimate_temporal_ar(
            C, temporal_lag_order, differencing_lag, POLICY_START_INDEX, temporal_ridge
        )
        raw_temporal, _ = temporal_raw_loss_and_half_gradient(
            C, temporal, apply_end=POLICY_START_INDEX
        )
    return raw_reconstruction, raw_spatial, raw_temporal


def loss_components(
    train: TrainingTensor,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    spatial_graph: SpatialGraph | None,
    spatial_enabled: bool,
    temporal_enabled: bool,
    temporal_lag_order: int,
    differencing_lag: int,
    temporal_ridge: float,
    loss_scales: LossScales,
    alpha_rec: float,
    alpha_spatial: float,
    alpha_temporal: float,
) -> LossComponents:
    pred = sparse_prediction_values(train.pickup, train.dropoff, train.time_index, A, B, C)
    x = train.values.astype(np.float64)
    x_norm_sq = float(np.dot(x, x))
    cross = float(np.dot(x, pred))
    model_norm_sq = cp_squared_norm(A, B, C[TRAINING_TIME])
    raw_reconstruction = 0.5 * (x_norm_sq - 2.0 * cross + model_norm_sq)
    raw_spatial = spatial_raw_loss(A, B, spatial_graph) if spatial_enabled else 0.0
    raw_temporal = 0.0
    if temporal_enabled:
        temporal = estimate_temporal_ar(
            C, temporal_lag_order, differencing_lag, POLICY_START_INDEX, temporal_ridge
        )
        raw_temporal, _ = temporal_raw_loss_and_half_gradient(
            C, temporal, apply_end=POLICY_START_INDEX
        )
    normalized_reconstruction = raw_reconstruction / loss_scales.reconstruction
    normalized_spatial = raw_spatial / loss_scales.spatial if spatial_enabled else 0.0
    normalized_temporal = raw_temporal / loss_scales.temporal if temporal_enabled else 0.0
    total = (
        alpha_rec * normalized_reconstruction
        + alpha_spatial * normalized_spatial
        + alpha_temporal * normalized_temporal
    )
    return LossComponents(
        total=total,
        raw_reconstruction=raw_reconstruction,
        raw_spatial=raw_spatial,
        raw_temporal=raw_temporal,
        normalized_reconstruction=normalized_reconstruction,
        normalized_spatial=normalized_spatial,
        normalized_temporal=normalized_temporal,
    )


def mttkrp_from_weights(
    train: TrainingTensor,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    mode: int,
    weights: np.ndarray,
) -> np.ndarray:
    rank = A.shape[1]
    values = weights.astype(np.float64)
    numerator = np.zeros((train.shape[mode], rank), dtype=np.float64)
    i = train.pickup
    j = train.dropoff
    k = train.time_index
    if mode == 0:
        for r in range(rank):
            numerator[:, r] = np.bincount(
                i, weights=values * B[j, r] * C[k, r], minlength=train.shape[mode]
            )
    elif mode == 1:
        for r in range(rank):
            numerator[:, r] = np.bincount(
                j, weights=values * A[i, r] * C[k, r], minlength=train.shape[mode]
            )
    elif mode == 2:
        for r in range(rank):
            numerator[:, r] = np.bincount(
                k, weights=values * A[i, r] * B[j, r], minlength=train.shape[mode]
            )
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return numerator.astype(np.float32)


def mttkrp(train: TrainingTensor, A: np.ndarray, B: np.ndarray, C: np.ndarray, mode: int) -> np.ndarray:
    return mttkrp_from_weights(train, A, B, C, mode, train.values)


def fit_nonnegative_cp(
    train: TrainingTensor,
    rank: int,
    iterations: int,
    lambda_reg: float,
    gamma: float,
    spatial_regularization_enabled: bool,
    temporal_regularization_enabled: bool,
    temporal_lag_order: int,
    differencing_lag: int,
    temporal_ridge: float,
    alpha_rec: float,
    alpha_spatial: float,
    alpha_temporal: float,
    seed: int,
    forecast_method: str = "hour-of-week",
) -> CPModel:
    rng = np.random.default_rng(seed + rank)
    I, J, K = train.shape
    A = rng.random((I, rank), dtype=np.float32) + 0.05
    B = rng.random((J, rank), dtype=np.float32) + 0.05
    C = rng.random((K, rank), dtype=np.float32) + 0.05
    A, B, C = normalize_cp(A, B, C, TRAINING_TIME)
    # Target rows receive no reconstruction updates. Forecast them explicitly
    # for every model variant so they cannot collapse to epsilon.
    C = forecast_time_factor(
        C,
        forecast_method,
        temporal_lag_order,
        differencing_lag,
        POLICY_START_INDEX,
        N_TIME,
        temporal_ridge,
    )

    eps = 1e-8
    outer_history = []
    inner_history = []
    factor_time_totals = {"pickup": 0.0, "dropoff": 0.0, "time": 0.0}
    factor_counts = {"pickup": 0, "dropoff": 0, "time": 0}
    spatial_graph = build_spatial_graph(train) if spatial_regularization_enabled else None
    scale_eps = 1e-8
    initial_raw_reconstruction, initial_raw_spatial, initial_raw_temporal = raw_loss_values(
        train=train,
        A=A,
        B=B,
        C=C,
        spatial_graph=spatial_graph,
        spatial_enabled=spatial_regularization_enabled,
        temporal_enabled=temporal_regularization_enabled,
        temporal_lag_order=temporal_lag_order,
        differencing_lag=differencing_lag,
        temporal_ridge=temporal_ridge,
    )
    loss_scales = LossScales(
        reconstruction=initial_raw_reconstruction + scale_eps,
        spatial=initial_raw_spatial + scale_eps,
        temporal=initial_raw_temporal + scale_eps,
    )
    rec_update_weight = alpha_rec / loss_scales.reconstruction if alpha_rec else 0.0
    spatial_update_weight = (
        alpha_spatial / loss_scales.spatial
        if spatial_regularization_enabled and alpha_spatial
        else 0.0
    )
    temporal_update_weight = (
        alpha_temporal / loss_scales.temporal
        if temporal_regularization_enabled and alpha_temporal
        else 0.0
    )

    def current_losses() -> LossComponents:
        return loss_components(
            train=train,
            A=A,
            B=B,
            C=C,
            spatial_graph=spatial_graph,
            spatial_enabled=spatial_regularization_enabled,
            temporal_enabled=temporal_regularization_enabled,
            temporal_lag_order=temporal_lag_order,
            differencing_lag=differencing_lag,
            temporal_ridge=temporal_ridge,
            loss_scales=loss_scales,
            alpha_rec=alpha_rec,
            alpha_spatial=alpha_spatial if spatial_regularization_enabled else 0.0,
            alpha_temporal=alpha_temporal if temporal_regularization_enabled else 0.0,
        )

    def trace_payload(losses: LossComponents) -> dict:
        return {
            "objective": losses.total,
            "balanced_total_objective": losses.total,
            "total_loss": losses.total,
            "reconstruction_loss": losses.raw_reconstruction,
            "spatial_regularization_loss": losses.raw_spatial,
            "temporal_regularization_loss": losses.raw_temporal,
            "raw_reconstruction_loss": losses.raw_reconstruction,
            "raw_spatial_regularization": losses.raw_spatial,
            "raw_temporal_regularization": losses.raw_temporal,
            "normalized_reconstruction_loss": losses.normalized_reconstruction,
            "normalized_spatial_regularization_loss": losses.normalized_spatial,
            "normalized_temporal_regularization_loss": losses.normalized_temporal,
            "reconstruction_scale": loss_scales.reconstruction,
            "spatial_scale": loss_scales.spatial,
            "temporal_scale": loss_scales.temporal,
            "alpha_rec": alpha_rec,
            "alpha_spatial": alpha_spatial,
            "alpha_temporal": alpha_temporal,
            "normalized_objective": losses.total / initial_objective,
            "objective_reduction_pct": safe_pct(
                initial_objective - losses.total, initial_objective
            ),
        }

    training_start = time.perf_counter()
    objective_start = time.perf_counter()
    initial_losses = current_losses()
    initial_objective = initial_losses.total
    initial_objective_time = time.perf_counter() - objective_start
    outer_history.append(
        {
            "rank": rank,
            "iteration": 0,
            **trace_payload(initial_losses),
            "iteration_time_seconds": 0.0,
            "objective_compute_seconds": initial_objective_time,
        }
    )

    final_objective = initial_objective
    final_losses = initial_losses
    objective_time_total = initial_objective_time
    objective_count = 1
    normalization_time_total = 0.0

    for iteration in range(1, iterations + 1):
        outer_start = time.perf_counter()
        global_inner_offset = (iteration - 1) * 3
        previous_A = A.copy()
        previous_B = B.copy()
        previous_C = C.copy()
        previous_losses = final_losses

        update_start = time.perf_counter()
        numerator = rec_update_weight * mttkrp(train, A, B, C, mode=0)
        denominator = rec_update_weight * (
            A @ ((B.T @ B) * (C[TRAINING_TIME].T @ C[TRAINING_TIME]))
        )
        if spatial_graph is not None and spatial_update_weight:
            numerator = numerator + 2.0 * spatial_update_weight * (spatial_graph.adjacency @ A)
            denominator = denominator + 2.0 * spatial_update_weight * (
                spatial_graph.degree[:, None] * A
            )
        if lambda_reg:
            denominator = denominator + lambda_reg * A
        denominator = denominator + eps
        A *= numerator / denominator
        A = np.maximum(A, eps)
        elapsed = time.perf_counter() - update_start
        factor_time_totals["pickup"] += elapsed
        factor_counts["pickup"] += 1
        objective_start = time.perf_counter()
        inner_losses = current_losses()
        objective_elapsed = time.perf_counter() - objective_start
        objective_time_total += objective_elapsed
        objective_count += 1
        inner_history.append(
            {
                "rank": rank,
                "outer_iteration": iteration,
                "factor_update_step": 1,
                "global_inner_step": global_inner_offset + 1,
                "factor": "pickup",
                **trace_payload(inner_losses),
                "update_time_seconds": elapsed,
                "objective_compute_seconds": objective_elapsed,
            }
        )

        update_start = time.perf_counter()
        numerator = rec_update_weight * mttkrp(train, A, B, C, mode=1)
        denominator = rec_update_weight * (
            B @ ((A.T @ A) * (C[TRAINING_TIME].T @ C[TRAINING_TIME]))
        )
        if spatial_graph is not None and spatial_update_weight:
            numerator = numerator + 2.0 * spatial_update_weight * (spatial_graph.adjacency @ B)
            denominator = denominator + 2.0 * spatial_update_weight * (
                spatial_graph.degree[:, None] * B
            )
        if lambda_reg:
            denominator = denominator + lambda_reg * B
        denominator = denominator + eps
        B *= numerator / denominator
        B = np.maximum(B, eps)
        elapsed = time.perf_counter() - update_start
        factor_time_totals["dropoff"] += elapsed
        factor_counts["dropoff"] += 1
        objective_start = time.perf_counter()
        inner_losses = current_losses()
        objective_elapsed = time.perf_counter() - objective_start
        objective_time_total += objective_elapsed
        objective_count += 1
        inner_history.append(
            {
                "rank": rank,
                "outer_iteration": iteration,
                "factor_update_step": 2,
                "global_inner_step": global_inner_offset + 2,
                "factor": "dropoff",
                **trace_payload(inner_losses),
                "update_time_seconds": elapsed,
                "objective_compute_seconds": objective_elapsed,
            }
        )

        update_start = time.perf_counter()
        numerator = rec_update_weight * mttkrp(train, A, B, C, mode=2)
        time_gram = (A.T @ A) * (B.T @ B)
        denominator = np.zeros_like(C, dtype=np.float64)
        denominator[TRAINING_TIME] = rec_update_weight * (C[TRAINING_TIME] @ time_gram)
        if temporal_regularization_enabled and temporal_update_weight:
            temporal = estimate_temporal_ar(
            C, temporal_lag_order, differencing_lag, POLICY_START_INDEX, temporal_ridge
            )
            _, temporal_half_gradient = temporal_raw_loss_and_half_gradient(
                C, temporal, apply_end=POLICY_START_INDEX, compute_gradient=True
            )
            numerator = numerator + 2.0 * temporal_update_weight * np.maximum(
                -temporal_half_gradient, 0.0
            )
            denominator = denominator + 2.0 * temporal_update_weight * np.maximum(
                temporal_half_gradient, 0.0
            )
        if lambda_reg:
            denominator = denominator + lambda_reg * C
        denominator = denominator + eps
        C *= numerator / denominator
        C = np.maximum(C, eps)
        elapsed = time.perf_counter() - update_start
        factor_time_totals["time"] += elapsed
        factor_counts["time"] += 1

        normalize_start = time.perf_counter()
        A, B, C = normalize_cp(A, B, C, TRAINING_TIME)
        C = forecast_time_factor(
            C,
            forecast_method,
            temporal_lag_order,
            differencing_lag,
            POLICY_START_INDEX,
            N_TIME,
            temporal_ridge,
        )
        normalization_time_total += time.perf_counter() - normalize_start

        objective_start = time.perf_counter()
        final_losses = current_losses()
        if final_losses.total > previous_losses.total:
            candidate_A = A.copy()
            candidate_B = B.copy()
            candidate_C = C.copy()
            accepted = False
            for step in (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125):
                A = np.maximum(previous_A + step * (candidate_A - previous_A), eps)
                B = np.maximum(previous_B + step * (candidate_B - previous_B), eps)
                C = np.maximum(previous_C + step * (candidate_C - previous_C), eps)
                A, B, C = normalize_cp(A, B, C, TRAINING_TIME)
                C = forecast_time_factor(
                    C,
                    forecast_method,
                    temporal_lag_order,
                    differencing_lag,
                    POLICY_START_INDEX,
                    N_TIME,
                    temporal_ridge,
                )
                trial_losses = current_losses()
                if trial_losses.total <= previous_losses.total:
                    final_losses = trial_losses
                    accepted = True
                    break
            if not accepted:
                A = previous_A
                B = previous_B
                C = previous_C
                final_losses = previous_losses
        final_objective = final_losses.total
        objective_elapsed = time.perf_counter() - objective_start
        objective_time_total += objective_elapsed
        objective_count += 1
        inner_history.append(
            {
                "rank": rank,
                "outer_iteration": iteration,
                "factor_update_step": 3,
                "global_inner_step": global_inner_offset + 3,
                "factor": "time",
                **trace_payload(final_losses),
                "update_time_seconds": elapsed,
                "objective_compute_seconds": objective_elapsed,
            }
        )
        outer_elapsed = time.perf_counter() - outer_start
        outer_history.append(
            {
                "rank": rank,
                "iteration": iteration,
                **trace_payload(final_losses),
                "iteration_time_seconds": outer_elapsed,
                "objective_compute_seconds": objective_elapsed,
            }
        )

    total_training_time = time.perf_counter() - training_start
    total_outer_time = sum(
        row["iteration_time_seconds"] for row in outer_history if row["iteration"] > 0
    )
    total_inner_time = sum(factor_time_totals.values())
    runtime = {
        "total_outer_loop_runtime_seconds": total_outer_time,
        "average_outer_loop_runtime_seconds": total_outer_time / iterations
        if iterations
        else np.nan,
        "total_inner_loop_runtime_seconds": total_inner_time,
        "average_inner_loop_runtime_seconds": total_inner_time / sum(factor_counts.values())
        if sum(factor_counts.values())
        else np.nan,
        "total_training_time_seconds": total_training_time,
        "objective_time_total_seconds": objective_time_total,
        "objective_count": objective_count,
        "normalization_time_total_seconds": normalization_time_total,
        "pickup_update_total_seconds": factor_time_totals["pickup"],
        "dropoff_update_total_seconds": factor_time_totals["dropoff"],
        "time_update_total_seconds": factor_time_totals["time"],
        "inner_loop_factor_updates": sum(factor_counts.values()),
    }
    return CPModel(
        pickup=A,
        dropoff=B,
        time_factor=C,
        rank=rank,
        iterations=iterations,
        gamma=gamma,
        spatial_regularization_enabled=spatial_regularization_enabled,
        temporal_regularization_enabled=temporal_regularization_enabled,
        temporal_lag_order=temporal_lag_order,
        differencing_lag=differencing_lag,
        alpha_rec=alpha_rec,
        alpha_spatial=alpha_spatial,
        alpha_temporal=alpha_temporal,
        loss_scales=loss_scales,
        lambda_reg=lambda_reg,
        initial_objective=initial_objective,
        final_objective=final_objective,
        objective_reduction_pct=safe_pct(initial_objective - final_objective, initial_objective),
        initial_losses=initial_losses,
        final_losses=final_losses,
        outer_history=outer_history,
        inner_history=inner_history,
        runtime=runtime,
    )


def factor_total(A: np.ndarray, B: np.ndarray, C: np.ndarray, scale: float) -> float:
    weights = np.sum(A, axis=0) * np.sum(B, axis=0) * np.sum(C, axis=0)
    return float(weights.sum() * scale)


def block_predicted_total(
    model: CPModel, baseline_time_indices: np.ndarray, scale: float, block_name: str
) -> float:
    block = BLOCKS[block_name]
    p_idx = block["pickup_ids"] - 1
    d_idx = block["dropoff_ids"] - 1
    weights = (
        model.pickup[p_idx].sum(axis=0)
        * model.dropoff[d_idx].sum(axis=0)
        * model.time_factor[baseline_time_indices].sum(axis=0)
    )
    return float(weights.sum() * scale)


def zone_time_prediction_total(
    model: CPModel, baseline_time_indices: np.ndarray, scale: float
) -> float:
    return factor_total(
        model.pickup, model.dropoff, model.time_factor[baseline_time_indices], scale
    )


def actual_block_total(tensor: SparseTensor, block_name: str) -> float:
    masks = block_masks(tensor)
    return float(tensor.values[masks[block_name]].sum())


def monthly_summary_rows(tensors: dict[str, SparseTensor]) -> list[dict]:
    rows = []
    for month, tensor in tensors.items():
        active_pickup = int(np.unique(tensor.pickup).size)
        active_dropoff = int(np.unique(tensor.dropoff).size)
        active_time = int(np.unique(tensor.time_index).size)
        rows.append(
            {
                "month": month,
                "tensor_shape": str(TENSOR_SHAPE),
                "time_index_min": int(tensor.time_index.min()),
                "time_index_max": int(tensor.time_index.max()),
                "hours_in_month": MONTH_HOURS[month],
                "nonzero_entries": tensor.nnz,
                "total_trips": tensor.total_trips,
                "active_pickup_zones": active_pickup,
                "active_dropoff_zones": active_dropoff,
                "active_time_steps": active_time,
                "raw_rows": tensor.raw_rows,
                "valid_rows": tensor.valid_rows,
                "dropped_rows": tensor.dropped_rows,
            }
        )
    return rows


def plot_outer_loss(model: CPModel, output_dir: Path) -> None:
    df = pd.DataFrame(model.outer_history)
    df = df[df["iteration"] > 0]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["iteration"], df["objective"], linewidth=1.8)
    ax.set_title(f"Outer-loop objective decrease, rank {model.rank}")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Objective")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    filename = (
        f"outer_loop_loss_rank{model.rank}_spatial_temporal.png"
        if model.spatial_regularization_enabled and model.temporal_regularization_enabled
        else f"outer_loop_loss_rank{model.rank}.png"
    )
    fig.savefig(output_dir / filename, dpi=200)
    plt.close(fig)


def plot_inner_loss(model: CPModel, output_dir: Path) -> None:
    df = pd.DataFrame(model.inner_history)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["global_inner_step"], df["objective"], linewidth=1.8)
    ax.set_title(f"Inner-loop objective decrease, rank {model.rank}")
    ax.set_xlabel("Cumulative factor-update step")
    ax.set_ylabel("Objective after factor update")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    filename = (
        f"inner_loop_loss_rank{model.rank}_spatial_temporal.png"
        if model.spatial_regularization_enabled and model.temporal_regularization_enabled
        else f"inner_loop_loss_rank{model.rank}.png"
    )
    fig.savefig(output_dir / filename, dpi=200)
    plt.close(fig)


def plot_regularized_loss_components(model: CPModel, output_dir: Path) -> None:
    df = pd.DataFrame(model.outer_history)
    trace = df[
        [
            "iteration",
            "raw_reconstruction_loss",
            "raw_spatial_regularization",
            "raw_temporal_regularization",
            "normalized_reconstruction_loss",
            "normalized_spatial_regularization_loss",
            "normalized_temporal_regularization_loss",
            "balanced_total_objective",
        ]
    ].rename(
        columns={
            "raw_spatial_regularization": "raw_spatial_regularization_loss",
            "raw_temporal_regularization": "raw_temporal_regularization_loss",
        }
    )
    trace["combined_normalized_total_loss"] = (
        trace["normalized_reconstruction_loss"]
        + trace["normalized_spatial_regularization_loss"]
        + trace["normalized_temporal_regularization_loss"]
    )
    trace.to_csv(
        output_dir / f"regularized_reweighted_loss_trace_rank{model.rank}.csv", index=False
    )
    trace.to_csv(output_dir / f"regularized_loss_trace_rank{model.rank}.csv", index=False)

    plot_specs = [
        (
            "raw_reconstruction_loss",
            "Raw reconstruction loss",
            f"raw_reconstruction_loss_rank{model.rank}.png",
        ),
        (
            "raw_spatial_regularization_loss",
            "Raw spatial regularization loss",
            f"raw_spatial_regularization_loss_rank{model.rank}.png",
        ),
        (
            "raw_temporal_regularization_loss",
            "Raw temporal regularization loss",
            f"raw_temporal_regularization_loss_rank{model.rank}.png",
        ),
        (
            "normalized_reconstruction_loss",
            "Normalized reconstruction loss",
            f"normalized_reconstruction_loss_rank{model.rank}.png",
        ),
        (
            "normalized_spatial_regularization_loss",
            "Normalized spatial regularization loss",
            f"normalized_spatial_regularization_loss_rank{model.rank}.png",
        ),
        (
            "normalized_temporal_regularization_loss",
            "Normalized temporal regularization loss",
            f"normalized_temporal_regularization_loss_rank{model.rank}.png",
        ),
        (
            "balanced_total_objective",
            "Balanced total objective",
            f"balanced_total_objective_rank{model.rank}.png",
        ),
    ]
    for column, title, filename in plot_specs:
        values = trace[column].astype(float)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(trace["iteration"], values, linewidth=1.8)
        ax.set_title(title)
        ax.set_xlabel("Outer-loop iteration")
        ax.set_ylabel("Loss / objective value")
        positive = values[values > 0]
        if positive.size and positive.max() / positive.min() > 100.0:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        trace["iteration"],
        trace["combined_normalized_total_loss"].astype(float),
        linewidth=1.8,
    )
    ax.set_title("Combined Normalized Total Loss")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Combined normalized total loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"combined_normalized_total_loss_rank{model.rank}.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for column, label in [
        ("raw_reconstruction_loss", "Reconstruction"),
        ("raw_spatial_regularization_loss", "Spatial"),
        ("raw_temporal_regularization_loss", "Temporal"),
    ]:
        ax.plot(trace["iteration"], trace[column].astype(float), linewidth=1.8, label=label)
    ax.set_title("Raw component losses")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Raw loss")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"raw_all_three_losses_logscale_rank{model.rank}.png", dpi=200)
    plt.close(fig)


def plot_rank_comparison(models: list[CPModel], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for model in models:
        df = pd.DataFrame(model.outer_history)
        df = df[df["iteration"] > 0]
        ax.plot(
            df["iteration"],
            df["objective"],
            linewidth=1.8,
            label=f"rank {model.rank}",
        )
    ax.set_title("Outer-loop objective decrease by rank")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Objective")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "rank12_vs_rank48_outer_loop_loss.png", dpi=200)
    plt.close(fig)


def write_summary(output_dir: Path, comparison: pd.DataFrame, block_df: pd.DataFrame) -> None:
    lines = [
        "Continuous-time NYC congestion-pricing tensor rank comparison",
        "",
        "Tensor design:",
        "  X(i,j,t) = trips from pickup TLC LocationID i to dropoff TLC LocationID j during continuous hour t.",
        f"  Tensor shape: {TENSOR_SHAPE}",
        "  Time range: 2024-12-01 00:00 through 2025-02-28 23:00.",
        "  Time dimension: 2160 = 744 December + 744 January + 672 February.",
        "",
        "Counterfactual design:",
        f"  Training period: {TRAINING_PERIOD}.",
        f"  Policy start: {POLICY_START}.",
        "  Prediction period: February 2025.",
        "  February temporal factors are forecast using pre-policy observations only.",
        "",
        "Rank comparison:",
        comparison.to_string(index=False),
        "",
        "Block-level impact:",
        block_df.to_string(index=False),
    ]
    (output_dir / "continuous_time_rank_comparison_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_rank(
    rank: int,
    train: TrainingTensor,
    february: SparseTensor,
    args: argparse.Namespace,
) -> tuple[CPModel, dict, list[dict]]:
    model = fit_nonnegative_cp(
        train=train,
        rank=rank,
        iterations=args.iterations,
        lambda_reg=args.lambda_reg,
        gamma=args.gamma,
        spatial_regularization_enabled=args.enable_spatial_regularization,
        temporal_regularization_enabled=args.enable_temporal_regularization,
        temporal_lag_order=args.temporal_lag_order,
        differencing_lag=args.differencing_lag,
        temporal_ridge=args.temporal_ridge,
        alpha_rec=args.alpha_rec,
        alpha_spatial=args.alpha_spatial,
        alpha_temporal=args.alpha_temporal,
        seed=args.seed,
        forecast_method=args.forecast_method,
    )
    predicted_total = factor_total(
        model.pickup, model.dropoff, model.time_factor[FEBRUARY_TIME], train.value_scale
    )
    observed_total = february.total_trips
    difference = predicted_total - observed_total
    row = {
        "rank": rank,
        "Tensor shape": str(TENSOR_SHAPE),
        "Time dimension": N_TIME,
        "Training period": TRAINING_PERIOD,
        "Prediction period": PREDICTION_PERIOD,
        "Outer-loop iterations": args.iterations,
        "Inner-loop factor updates": model.runtime["inner_loop_factor_updates"],
        "gamma value": args.gamma,
        "Spatial regularization enabled": bool(args.enable_spatial_regularization),
        "Temporal regularization enabled": bool(args.enable_temporal_regularization),
        "Forecast method": args.forecast_method,
        "Temporal lag order (d)": args.temporal_lag_order,
        "Differencing lag (m)": args.differencing_lag,
        "alpha_rec": args.alpha_rec,
        "alpha_spatial": args.alpha_spatial,
        "alpha_temporal": args.alpha_temporal,
        "Reconstruction scale": model.loss_scales.reconstruction,
        "Spatial scale": model.loss_scales.spatial,
        "Temporal scale": model.loss_scales.temporal,
        "Initial total objective": model.initial_objective,
        "Final total objective": model.final_objective,
        "Total objective reduction %": model.objective_reduction_pct,
        "Initial reconstruction loss": model.initial_losses.raw_reconstruction,
        "Final reconstruction loss": model.final_losses.raw_reconstruction,
        "Initial spatial regularization loss": model.initial_losses.raw_spatial,
        "Final spatial regularization loss": model.final_losses.raw_spatial,
        "Initial temporal regularization loss": model.initial_losses.raw_temporal,
        "Final temporal regularization loss": model.final_losses.raw_temporal,
        "Initial normalized reconstruction loss": model.initial_losses.normalized_reconstruction,
        "Final normalized reconstruction loss": model.final_losses.normalized_reconstruction,
        "Initial normalized spatial regularization loss": model.initial_losses.normalized_spatial,
        "Final normalized spatial regularization loss": model.final_losses.normalized_spatial,
        "Initial normalized temporal regularization loss": model.initial_losses.normalized_temporal,
        "Final normalized temporal regularization loss": model.final_losses.normalized_temporal,
        "Total outer-loop runtime": model.runtime["total_outer_loop_runtime_seconds"],
        "Average outer-loop runtime": model.runtime["average_outer_loop_runtime_seconds"],
        "Total inner-loop runtime": model.runtime["total_inner_loop_runtime_seconds"],
        "Average inner-loop runtime": model.runtime["average_inner_loop_runtime_seconds"],
        "Total training time": model.runtime["total_training_time_seconds"],
        "Predicted February 2025 without congestion pricing": predicted_total,
        "Observed February 2025 with congestion pricing": observed_total,
        "Difference = Predicted - Observed": difference,
        "Percent difference": safe_pct(difference, observed_total),
    }
    block_rows = []
    for block_name, block_info in BLOCKS.items():
        block = BLOCKS[block_name]
        p_idx = block["pickup_ids"] - 1
        d_idx = block["dropoff_ids"] - 1
        weights = (
            model.pickup[p_idx].sum(axis=0)
            * model.dropoff[d_idx].sum(axis=0)
            * model.time_factor[FEBRUARY_TIME].sum(axis=0)
        )
        predicted = float(weights.sum() * train.value_scale)
        observed = actual_block_total(february, block_name)
        block_rows.append(
            {
                "rank": rank,
                "block": block_name,
                "block_label": block_info["label"],
                "predicted": predicted,
                "observed": observed,
                "difference": predicted - observed,
            }
        )
    return model, row, block_rows


def main() -> None:
    full_script_start = time.perf_counter()
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    parquet_paths = resolve_parquet_paths(args.data_dir)
    run_configuration = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "command_line": [sys.executable, *sys.argv],
        "arguments": vars(args),
        "policy_start": POLICY_START,
        "training_period": TRAINING_PERIOD,
        "prediction_period": PREDICTION_PERIOD,
        "input_files": {
            month: {"path": path, "bytes": path.stat().st_size}
            for month, path in parquet_paths.items()
        },
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
    }
    (output_dir / "run_configuration.json").write_text(
        json.dumps(run_configuration, indent=2, default=str) + "\n", encoding="utf-8"
    )
    data_load_start = time.perf_counter()
    raw_months = {
        month: load_month_dataframe(parquet_paths[month])
        for month in ["2024-12", "2025-01", "2025-02"]
    }
    data_loading_time = time.perf_counter() - data_load_start

    tensor_start = time.perf_counter()
    tensors = {
        month: construct_month_sparse(month, raw_months[month][0], raw_months[month][1])
        for month in ["2024-12", "2025-01", "2025-02"]
    }
    continuous_tensor = concatenate_sparse(
        [tensors[m] for m in ["2024-12", "2025-01", "2025-02"]]
    )
    train = build_training_tensor(
        concatenate_sparse([tensors[m] for m in ["2024-12", "2025-01"]])
    )
    february = tensors["2025-02"]
    tensor_construction_time = time.perf_counter() - tensor_start

    export_start = time.perf_counter()
    pd.DataFrame(monthly_summary_rows(tensors)).to_csv(
        output_dir / "monthly_continuous_time_summary.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "tensor_shape": str(TENSOR_SHAPE),
                "time_dimension": N_TIME,
                "start_time": str(TENSOR_START),
                "end_time_inclusive": "2025-02-28 23:00:00",
                "nonzero_entries": continuous_tensor.nnz,
                "total_trips": continuous_tensor.total_trips,
                "training_period": TRAINING_PERIOD,
                "policy_start": str(POLICY_START),
                "prediction_period": PREDICTION_PERIOD,
                "training_time_index_min": int(train.time_index.min()),
                "training_time_index_max": int(train.time_index.max()),
                "prediction_time_index_min": int(FEBRUARY_TIME.min()),
                "prediction_time_index_max": int(FEBRUARY_TIME.max()),
            }
        ]
    ).to_csv(output_dir / "continuous_time_tensor_definition.csv", index=False)
    plot_export_time = time.perf_counter() - export_start

    rank = args.rank
    model, row, block_rows = run_rank(rank, train, february, args)
    export_start = time.perf_counter()
    np.savez_compressed(
        output_dir / f"trained_factors_rank{rank}.npz",
        pickup_factor=model.pickup,
        dropoff_factor=model.dropoff,
        time_factor=model.time_factor,
        rank=rank,
        iterations=args.iterations,
        policy_start_index=POLICY_START_INDEX,
        tensor_shape=np.asarray(TENSOR_SHAPE, dtype=np.int64),
        value_scale=train.value_scale,
    )
    pd.DataFrame(model.outer_history).to_csv(
        output_dir / f"outer_loop_trace_rank{rank}.csv", index=False
    )
    pd.DataFrame(model.inner_history).to_csv(
        output_dir / f"inner_loop_trace_rank{rank}.csv", index=False
    )
    pd.DataFrame([model.runtime]).to_csv(
        output_dir / f"runtime_rank{rank}.csv", index=False
    )
    plot_outer_loss(model, output_dir)
    plot_inner_loss(model, output_dir)
    plot_regularized_loss_components(model, output_dir)
    plot_export_time += time.perf_counter() - export_start

    export_start = time.perf_counter()
    comparison = pd.DataFrame([row])
    block_df = pd.DataFrame(block_rows)
    comparison.to_csv(output_dir / f"final_result_rank{rank}.csv", index=False)
    block_df.to_csv(output_dir / f"block_level_impact_rank{rank}.csv", index=False)
    write_summary(output_dir, comparison, block_df)
    plot_export_time += time.perf_counter() - export_start

    full_script_runtime = time.perf_counter() - full_script_start
    comparison["Full script runtime"] = full_script_runtime
    comparison["Data loading time"] = data_loading_time
    comparison["Tensor construction time"] = tensor_construction_time
    comparison["Model optimization time"] = model.runtime["total_training_time_seconds"]
    comparison["Plot/export time"] = plot_export_time
    comparison.to_csv(output_dir / f"final_result_rank{rank}.csv", index=False)
    comparison[
        [
            "rank",
            "Full script runtime",
            "Data loading time",
            "Tensor construction time",
            "Model optimization time",
            "Plot/export time",
            "Total outer-loop runtime",
            "Average outer-loop runtime",
            "Total inner-loop runtime",
            "Average inner-loop runtime",
        ]
    ].to_csv(output_dir / f"runtime_summary_rank{rank}.csv", index=False)
    counterfactual_lines = [
        f"rank: {rank}",
        f"tensor_shape: {TENSOR_SHAPE}",
        f"time_dimension: {N_TIME}",
        f"outer_loop_iterations: {args.iterations}",
        f"inner_loop_factor_updates: {model.runtime['inner_loop_factor_updates']}",
        f"gamma_value: {args.gamma}",
        f"spatial_regularization_enabled: {bool(args.enable_spatial_regularization)}",
        f"temporal_regularization_enabled: {bool(args.enable_temporal_regularization)}",
        f"temporal_lag_order_d: {args.temporal_lag_order}",
        f"differencing_lag_m: {args.differencing_lag}",
        f"predicted_february_without_congestion_pricing: {row['Predicted February 2025 without congestion pricing']}",
        f"observed_february_with_congestion_pricing: {row['Observed February 2025 with congestion pricing']}",
        f"difference_predicted_minus_observed: {row['Difference = Predicted - Observed']}",
        f"percent_difference: {row['Percent difference']}",
    ]
    (output_dir / f"counterfactual_summary_rank{rank}.txt").write_text(
        "\n".join(counterfactual_lines) + "\n", encoding="utf-8"
    )

    concise = comparison[
        [
            "rank",
            "Tensor shape",
            "Time dimension",
            "Outer-loop iterations",
            "Inner-loop factor updates",
            "gamma value",
            "Spatial regularization enabled",
            "Temporal regularization enabled",
            "Temporal lag order (d)",
            "Differencing lag (m)",
            "Full script runtime",
            "Data loading time",
            "Tensor construction time",
            "Model optimization time",
            "Plot/export time",
            "Total outer-loop runtime",
            "Average outer-loop runtime",
            "Total inner-loop runtime",
            "Average inner-loop runtime",
            "Initial total objective",
            "Final total objective",
            "Total objective reduction %",
            "Initial reconstruction loss",
            "Final reconstruction loss",
            "Initial spatial regularization loss",
            "Final spatial regularization loss",
            "Initial temporal regularization loss",
            "Final temporal regularization loss",
            "Predicted February 2025 without congestion pricing",
            "Observed February 2025 with congestion pricing",
            "Difference = Predicted - Observed",
            "Percent difference",
        ]
    ].copy()
    print(concise.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))


if __name__ == "__main__":
    main()
