#!/usr/bin/env python3
"""
NYC congestion-pricing tensor completion with a 672-step day-hour time axis.

Tensor:
    pickup TLC LocationID x dropoff TLC LocationID x chronological hour

Entry:
    X(i, j, t) = taxi trips from pickup LocationID i to dropoff LocationID j
                 during chronological hour t within the first 28 days.

Time:
    t = 0 is day 1, 00:00-00:59
    t = 1 is day 1, 01:00-01:59
    ...
    t = 24 is day 2, 00:00-00:59

All months are cropped to the first 28 days, so every monthly tensor has shape:
    265 x 265 x 672

The CP model trains on a sparse representation of the 4-way tensor:
    pickup x dropoff x time x month

Run:
    python nyc_congestion_pricing_tensor_completion_672time.py --data-dir ~/Downloads
"""

from __future__ import annotations

import argparse
import io
import os
import ssl
import time
import urllib.request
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
    "2024-09": "yellow_tripdata_2024-09.parquet",
    "2024-10": "yellow_tripdata_2024-10.parquet",
    "2024-11": "yellow_tripdata_2024-11.parquet",
    "2024-12": "yellow_tripdata_2024-12.parquet",
    "2025-01": "yellow_tripdata_2025-01.parquet",
    "2025-02": "yellow_tripdata_2025-02.parquet",
}

FIRST_N_DAYS = 28
N_TIME = FIRST_N_DAYS * 24
LOCATION_IDS = np.arange(1, 266, dtype=np.int64)
N_ZONES = len(LOCATION_IDS)
TENSOR_SHAPE = (N_ZONES, N_ZONES, N_TIME)
TENSOR_SIZE = int(np.prod(TENSOR_SHAPE))
REQUIRED_COLUMNS = ["tpep_pickup_datetime", "PULocationID", "DOLocationID"]
TLC_ZONE_LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"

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
    [x for x in LOCATION_IDS if int(x) not in CRZ_LOCATION_SET], dtype=np.int64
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
class SparseMonthTensor:
    month: str
    pickup: np.ndarray
    dropoff: np.ndarray
    time_index: np.ndarray
    values: np.ndarray
    raw_rows: int
    valid_rows: int
    dropped_rows: int

    @property
    def nnz(self):
        return int(len(self.values))

    @property
    def total_trips(self):
        return float(self.values.sum())


@dataclass
class SparseTrainTensor4D:
    pickup: np.ndarray
    dropoff: np.ndarray
    time_index: np.ndarray
    month_index: np.ndarray
    values: np.ndarray
    shape: tuple[int, int, int, int]
    value_scale: float
    train_months: list[str]


@dataclass
class OptimizationTrace:
    initial_objective: float
    outer_history: list[dict]
    inner_history: list[dict]
    runtime_rows: list[dict]


@dataclass
class CPModel:
    pickup: np.ndarray
    dropoff: np.ndarray
    time_factor: np.ndarray
    month: np.ndarray
    loss_history: np.ndarray
    rank: int
    lambda_reg: float
    iterations: int
    trace: OptimizationTrace


@dataclass
class PredictionResult:
    name: str
    train_months: list[str]
    target_month: str
    predicted: dict
    actual: SparseMonthTensor | None
    model: CPModel
    train_scale: float
    calibration_scale: float
    target_total: float


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="672-time-step NYC congestion-pricing tensor completion."
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "nyc_congestion_pricing_tensor_completion_672time_outputs",
    )
    parser.add_argument("--zone-lookup", type=Path, default=None)
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--lambda-reg", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batch-size", type=int, default=250_000)
    parser.add_argument("--objective-every", type=int, default=5)
    parser.add_argument("--max-total-ape", type=float, default=20.0)
    parser.add_argument("--max-primary-block-ape", type=float, default=35.0)
    parser.add_argument("--max-time-wape", type=float, default=35.0)
    parser.add_argument("--max-relative-error", type=float, default=1.10)
    parser.add_argument("--force-counterfactual", action="store_true")
    return parser.parse_args()


def candidate_data_dirs(data_dir):
    script_dir = Path(__file__).resolve().parent
    candidates = []
    if data_dir is not None:
        candidates.append(data_dir.expanduser())
    candidates.extend([script_dir, Path.cwd(), Path.home() / "Downloads"])
    result = []
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            result.append(resolved)
    return result


def resolve_parquet_paths(data_dir):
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
            + "\n".join("  - " + name for name in missing)
            + "\nSearched:\n"
            + "\n".join("  - " + str(path) for path in search_dirs)
        )
    return paths


def require_parquet_engine():
    try:
        import pyarrow  # noqa: F401

        return
    except ImportError:
        pass
    try:
        import fastparquet  # noqa: F401

        return
    except ImportError:
        pass
    raise ImportError("Install pyarrow or fastparquet to read parquet files.")


def download_text(url):
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.read().decode("utf-8")
    except ssl.SSLCertVerificationError:
        context = ssl._create_unverified_context()
        with urllib.request.urlopen(url, timeout=30, context=context) as response:
            return response.read().decode("utf-8")
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ssl.SSLCertVerificationError):
            context = ssl._create_unverified_context()
            with urllib.request.urlopen(url, timeout=30, context=context) as response:
                return response.read().decode("utf-8")
        raise


def load_zone_lookup(zone_lookup_path, output_dir):
    if zone_lookup_path is not None:
        lookup = pd.read_csv(zone_lookup_path.expanduser())
    else:
        local_candidates = [
            Path(__file__).resolve().parent / "taxi_zone_lookup.csv",
            Path(__file__).resolve().parent
            / "nyc_congestion_pricing_tensor_outputs"
            / "taxi_zone_lookup.csv",
            output_dir / "taxi_zone_lookup.csv",
        ]
        local_file = next((path for path in local_candidates if path.exists()), None)
        if local_file is not None:
            lookup = pd.read_csv(local_file)
        else:
            lookup = pd.read_csv(io.StringIO(download_text(TLC_ZONE_LOOKUP_URL)))
            output_dir.mkdir(parents=True, exist_ok=True)
            lookup.to_csv(output_dir / "taxi_zone_lookup.csv", index=False)
    lookup["LocationID"] = lookup["LocationID"].astype(int)
    return lookup


def zone_name_map(lookup):
    mapping = {}
    for row in lookup.itertuples(index=False):
        zone = row.Zone if pd.notna(row.Zone) else "N/A"
        borough = row.Borough if pd.notna(row.Borough) else "N/A"
        mapping[int(row.LocationID)] = f"{zone} ({borough})"
    return mapping


def safe_pct(numer, denom):
    return 100.0 * numer / denom if denom else np.nan


def build_monthly_sparse_tensor(month, parquet_path):
    df = pd.read_parquet(parquet_path, columns=REQUIRED_COLUMNS)
    raw_rows = len(df)
    clean = df.copy()
    clean["pickup_datetime"] = pd.to_datetime(
        clean["tpep_pickup_datetime"], errors="coerce"
    )
    clean["PULocationID"] = pd.to_numeric(clean["PULocationID"], errors="coerce")
    clean["DOLocationID"] = pd.to_numeric(clean["DOLocationID"], errors="coerce")
    clean = clean.dropna(subset=["pickup_datetime", "PULocationID", "DOLocationID"])

    start = pd.Period(month, freq="M").to_timestamp()
    end = start + pd.Timedelta(days=FIRST_N_DAYS)
    clean = clean[
        (clean["pickup_datetime"] >= start) & (clean["pickup_datetime"] < end)
    ].copy()
    clean["PULocationID"] = clean["PULocationID"].astype(int)
    clean["DOLocationID"] = clean["DOLocationID"].astype(int)
    clean = clean[
        clean["PULocationID"].between(1, N_ZONES)
        & clean["DOLocationID"].between(1, N_ZONES)
    ].copy()
    elapsed_hours = (
        (clean["pickup_datetime"] - start).dt.total_seconds() // 3600
    ).astype(int)
    clean["time_index"] = elapsed_hours
    clean = clean[clean["time_index"].between(0, N_TIME - 1)].copy()

    grouped = (
        clean.groupby(["PULocationID", "DOLocationID", "time_index"], observed=True)
        .size()
        .reset_index(name="trip_count")
    )
    return SparseMonthTensor(
        month=month,
        pickup=grouped["PULocationID"].to_numpy(np.int64) - 1,
        dropoff=grouped["DOLocationID"].to_numpy(np.int64) - 1,
        time_index=grouped["time_index"].to_numpy(np.int64),
        values=grouped["trip_count"].to_numpy(np.float32),
        raw_rows=raw_rows,
        valid_rows=len(clean),
        dropped_rows=raw_rows - len(clean),
    )


def block_masks_for_month(monthly):
    pickup_inside = np.isin(monthly.pickup + 1, CRZ_LOCATION_IDS)
    dropoff_inside = np.isin(monthly.dropoff + 1, CRZ_LOCATION_IDS)
    return {
        "A": pickup_inside & dropoff_inside,
        "B": ~pickup_inside & dropoff_inside,
        "C": pickup_inside & ~dropoff_inside,
        "D": ~pickup_inside & ~dropoff_inside,
    }


def monthly_tensor_summary(monthly):
    active_pickup = int(np.unique(monthly.pickup).size)
    active_dropoff = int(np.unique(monthly.dropoff).size)
    active_time = int(np.unique(monthly.time_index).size)
    return {
        "month": monthly.month,
        "tensor_definition": "pickup_zone x dropoff_zone x chronological_hour",
        "tensor_shape": str(TENSOR_SHAPE),
        "pickup_axis_size": N_ZONES,
        "dropoff_axis_size": N_ZONES,
        "time_axis_size": N_TIME,
        "cropped_days": FIRST_N_DAYS,
        "total_entries": TENSOR_SIZE,
        "nonzero_entries": monthly.nnz,
        "zero_entries": TENSOR_SIZE - monthly.nnz,
        "sparsity_pct": safe_pct(TENSOR_SIZE - monthly.nnz, TENSOR_SIZE),
        "density_pct": safe_pct(monthly.nnz, TENSOR_SIZE),
        "total_trips": monthly.total_trips,
        "active_pickup_zones": active_pickup,
        "active_dropoff_zones": active_dropoff,
        "active_time_steps": active_time,
        "raw_rows": monthly.raw_rows,
        "valid_rows_first_28_days": monthly.valid_rows,
        "dropped_rows": monthly.dropped_rows,
    }


def monthly_block_summaries(monthly):
    rows = []
    time_rows = []
    masks = block_masks_for_month(monthly)
    for block_name, block_info in BLOCKS.items():
        mask = masks[block_name]
        values = monthly.values[mask]
        time_idx = monthly.time_index[mask]
        block_shape = (
            len(block_info["pickup_ids"]),
            len(block_info["dropoff_ids"]),
            N_TIME,
        )
        block_entries = int(np.prod(block_shape))
        block_nnz = int(len(values))
        rows.append(
            {
                "month": monthly.month,
                "block": block_name,
                "block_label": block_info["label"],
                "block_shape": str(block_shape),
                "total_entries": block_entries,
                "nonzero_entries": block_nnz,
                "zero_entries": block_entries - block_nnz,
                "sparsity_pct": safe_pct(block_entries - block_nnz, block_entries),
                "density_pct": safe_pct(block_nnz, block_entries),
                "total_trips": float(values.sum()),
            }
        )
        totals = np.bincount(time_idx, weights=values, minlength=N_TIME)
        for t, total in enumerate(totals):
            time_rows.append(
                {
                    "month": monthly.month,
                    "block": block_name,
                    "block_label": block_info["label"],
                    "time_index": t,
                    "day": (t // 24) + 1,
                    "hour": t % 24,
                    "trip_count": float(total),
                }
            )
    return rows, time_rows


def build_training_sparse(months, tensors):
    pickup_parts = []
    dropoff_parts = []
    time_parts = []
    month_parts = []
    value_parts = []
    positives = []
    for month_idx, month in enumerate(months):
        tensor = tensors[month]
        pickup_parts.append(tensor.pickup)
        dropoff_parts.append(tensor.dropoff)
        time_parts.append(tensor.time_index)
        month_parts.append(np.full(tensor.nnz, month_idx, dtype=np.int64))
        value_parts.append(tensor.values)
        positives.append(tensor.values[tensor.values > 0])
    values = np.concatenate(value_parts).astype(np.float32)
    positive = np.concatenate(positives) if positives else values[values > 0]
    scale = float(np.percentile(positive, 99)) if positive.size else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return SparseTrainTensor4D(
        pickup=np.concatenate(pickup_parts).astype(np.int64),
        dropoff=np.concatenate(dropoff_parts).astype(np.int64),
        time_index=np.concatenate(time_parts).astype(np.int64),
        month_index=np.concatenate(month_parts).astype(np.int64),
        values=(values / scale).astype(np.float32),
        shape=(N_ZONES, N_ZONES, N_TIME, len(months)),
        value_scale=scale,
        train_months=list(months),
    )


def normalize_cp(A, B, C, T, eps=1e-10):
    rank = A.shape[1]
    for r in range(rank):
        norms = [
            max(np.linalg.norm(A[:, r]), eps),
            max(np.linalg.norm(B[:, r]), eps),
            max(np.linalg.norm(C[:, r]), eps),
            max(np.linalg.norm(T[:, r]), eps),
        ]
        scale = (norms[0] * norms[1] * norms[2] * norms[3]) ** 0.25
        A[:, r] *= scale / norms[0]
        B[:, r] *= scale / norms[1]
        C[:, r] *= scale / norms[2]
        T[:, r] *= scale / norms[3]
    return A, B, C, T


def cp_squared_norm_4d(A, B, C, T):
    gram = (A.T @ A) * (B.T @ B) * (C.T @ C) * (T.T @ T)
    return float(np.sum(gram))


def cp_squared_norm_3d(A, B, C, target_factor, scale=1.0):
    weighted = C * target_factor.reshape(1, -1)
    gram = (A.T @ A) * (B.T @ B) * (weighted.T @ weighted)
    return float(np.sum(gram)) * scale * scale


def sparse_prediction_values_4d(train, A, B, C, T, batch_size):
    result = np.zeros(len(train.values), dtype=np.float64)
    rank = A.shape[1]
    i = train.pickup
    j = train.dropoff
    k = train.time_index
    m = train.month_index
    for r in range(rank):
        result += A[i, r] * B[j, r] * C[k, r] * T[m, r]
    return result


def sparse_prediction_values_3d(monthly, A, B, C, target_factor, scale, batch_size):
    result = np.zeros(monthly.nnz, dtype=np.float64)
    rank = A.shape[1]
    i = monthly.pickup
    j = monthly.dropoff
    k = monthly.time_index
    for r in range(rank):
        result += A[i, r] * B[j, r] * C[k, r] * target_factor[r]
    result *= scale
    return result


def regularized_loss_sparse(train, A, B, C, T, lambda_reg, batch_size):
    pred_at_nnz = sparse_prediction_values_4d(train, A, B, C, T, batch_size)
    x = train.values.astype(np.float64)
    x_norm_sq = float(np.sum(x * x))
    cross = float(np.dot(x, pred_at_nnz))
    model_norm_sq = cp_squared_norm_4d(A, B, C, T)
    data_loss = 0.5 * (x_norm_sq - 2.0 * cross + model_norm_sq)
    reg_loss = 0.5 * lambda_reg * float(
        np.sum(A * A) + np.sum(B * B) + np.sum(C * C) + np.sum(T * T)
    )
    return data_loss + reg_loss


def mttkrp_sparse(train, factors, mode, batch_size):
    A, B, C, T = factors
    dims = train.shape
    rank = A.shape[1]
    numerator = np.zeros((dims[mode], rank), dtype=np.float64)
    values = train.values.astype(np.float64)
    i = train.pickup
    j = train.dropoff
    k = train.time_index
    m = train.month_index
    if mode == 0:
        rows = i
        for r in range(rank):
            weights = values * B[j, r] * C[k, r] * T[m, r]
            numerator[:, r] = np.bincount(rows, weights=weights, minlength=dims[mode])
    elif mode == 1:
        rows = j
        for r in range(rank):
            weights = values * A[i, r] * C[k, r] * T[m, r]
            numerator[:, r] = np.bincount(rows, weights=weights, minlength=dims[mode])
    elif mode == 2:
        rows = k
        for r in range(rank):
            weights = values * A[i, r] * B[j, r] * T[m, r]
            numerator[:, r] = np.bincount(rows, weights=weights, minlength=dims[mode])
    elif mode == 3:
        rows = m
        for r in range(rank):
            weights = values * A[i, r] * B[j, r] * C[k, r]
            numerator[:, r] = np.bincount(rows, weights=weights, minlength=dims[mode])
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return numerator.astype(np.float32)


def fit_nonnegative_cp_sparse(
    train, rank, iterations, lambda_reg, seed, label, batch_size, objective_every
):
    rng = np.random.default_rng(seed)
    I, J, K, M = train.shape
    A = rng.random((I, rank), dtype=np.float32) + 0.05
    B = rng.random((J, rank), dtype=np.float32) + 0.05
    C = rng.random((K, rank), dtype=np.float32) + 0.05
    T = rng.random((M, rank), dtype=np.float32) + 0.05
    A, B, C, T = normalize_cp(A, B, C, T)

    eps = 1e-8
    loss_history = []
    outer_history = []
    inner_history = []
    factor_time_totals = {"pickup": 0.0, "dropoff": 0.0, "time": 0.0, "month": 0.0}
    factor_counts = {name: 0 for name in factor_time_totals}
    objective_time_total = 0.0
    objective_count = 0
    normalization_time_total = 0.0
    total_training_start = time.perf_counter()

    objective_start = time.perf_counter()
    initial_objective = regularized_loss_sparse(
        train, A, B, C, T, lambda_reg, batch_size
    )
    objective_elapsed = time.perf_counter() - objective_start
    objective_time_total += objective_elapsed
    objective_count += 1
    outer_history.append(
        {
            "iteration": 0,
            "objective": initial_objective,
            "normalized_objective": 1.0,
            "objective_reduction_pct": 0.0,
            "iteration_time_seconds": 0.0,
            "objective_compute_seconds": objective_elapsed,
        }
    )

    def record_update(iteration, factor_name, factor_step, global_step, elapsed):
        inner_history.append(
            {
                "outer_iteration": iteration,
                "factor_update_step": factor_step,
                "global_inner_step": global_step,
                "factor": factor_name,
                "objective_before": np.nan,
                "objective_after": np.nan,
                "objective_change": np.nan,
                "objective_reduction_pct_from_initial": np.nan,
                "update_time_seconds": elapsed,
                "objective_compute_seconds": 0.0,
            }
        )

    for iteration in range(1, iterations + 1):
        outer_start = time.perf_counter()
        global_inner_offset = (iteration - 1) * 4

        update_start = time.perf_counter()
        gram_B = B.T @ B
        gram_C = C.T @ C
        gram_T = T.T @ T
        numerator = mttkrp_sparse(train, (A, B, C, T), 0, batch_size)
        denominator = A @ (gram_B * gram_C * gram_T) + lambda_reg * A + eps
        A *= numerator / denominator
        update_elapsed = time.perf_counter() - update_start
        factor_time_totals["pickup"] += update_elapsed
        factor_counts["pickup"] += 1
        record_update(
            iteration,
            "pickup",
            1,
            global_inner_offset + 1,
            update_elapsed,
        )

        update_start = time.perf_counter()
        gram_A = A.T @ A
        gram_C = C.T @ C
        gram_T = T.T @ T
        numerator = mttkrp_sparse(train, (A, B, C, T), 1, batch_size)
        denominator = B @ (gram_A * gram_C * gram_T) + lambda_reg * B + eps
        B *= numerator / denominator
        update_elapsed = time.perf_counter() - update_start
        factor_time_totals["dropoff"] += update_elapsed
        factor_counts["dropoff"] += 1
        record_update(
            iteration,
            "dropoff",
            2,
            global_inner_offset + 2,
            update_elapsed,
        )

        update_start = time.perf_counter()
        gram_A = A.T @ A
        gram_B = B.T @ B
        gram_T = T.T @ T
        numerator = mttkrp_sparse(train, (A, B, C, T), 2, batch_size)
        denominator = C @ (gram_A * gram_B * gram_T) + lambda_reg * C + eps
        C *= numerator / denominator
        update_elapsed = time.perf_counter() - update_start
        factor_time_totals["time"] += update_elapsed
        factor_counts["time"] += 1
        record_update(
            iteration,
            "time",
            3,
            global_inner_offset + 3,
            update_elapsed,
        )

        update_start = time.perf_counter()
        gram_A = A.T @ A
        gram_B = B.T @ B
        gram_C = C.T @ C
        numerator = mttkrp_sparse(train, (A, B, C, T), 3, batch_size)
        denominator = T @ (gram_A * gram_B * gram_C) + lambda_reg * T + eps
        T *= numerator / denominator
        update_elapsed = time.perf_counter() - update_start
        factor_time_totals["month"] += update_elapsed
        factor_counts["month"] += 1
        record_update(
            iteration,
            "month",
            4,
            global_inner_offset + 4,
            update_elapsed,
        )

        normalize_start = time.perf_counter()
        A, B, C, T = normalize_cp(A, B, C, T)
        normalization_time_total += time.perf_counter() - normalize_start
        outer_elapsed = time.perf_counter() - outer_start
        should_compute_objective = (
            iteration == 1
            or iteration == iterations
            or (objective_every > 0 and iteration % objective_every == 0)
        )
        objective_elapsed = 0.0
        if should_compute_objective:
            objective_start = time.perf_counter()
            loss = regularized_loss_sparse(train, A, B, C, T, lambda_reg, batch_size)
            objective_elapsed = time.perf_counter() - objective_start
            objective_time_total += objective_elapsed
            objective_count += 1
            loss_history.append(loss)
        else:
            loss = np.nan
        outer_history.append(
            {
                "iteration": iteration,
                "objective": loss,
                "normalized_objective": loss / initial_objective
                if initial_objective and np.isfinite(loss)
                else np.nan,
                "objective_reduction_pct": safe_pct(
                    initial_objective - loss, initial_objective
                )
                if np.isfinite(loss)
                else np.nan,
                "iteration_time_seconds": outer_elapsed,
                "objective_compute_seconds": objective_elapsed,
            }
        )
        if should_compute_objective:
            print(f"{label}: iteration {iteration:4d} | objective = {loss:.6e}")

    total_training_time = time.perf_counter() - total_training_start
    runtime_rows = [
        {
            "Operation": "Total training",
            "Total Time Seconds": total_training_time,
            "Average Time Seconds": total_training_time,
            "Count": 1,
        },
        {
            "Operation": "Outer loop",
            "Total Time Seconds": sum(
                row["iteration_time_seconds"]
                for row in outer_history
                if row["iteration"] > 0
            ),
            "Average Time Seconds": np.mean(
                [
                    row["iteration_time_seconds"]
                    for row in outer_history
                    if row["iteration"] > 0
                ]
            )
            if iterations
            else np.nan,
            "Count": iterations,
        },
    ]
    for factor in ["pickup", "dropoff", "time", "month"]:
        total = factor_time_totals[factor]
        count = factor_counts[factor]
        runtime_rows.append(
            {
                "Operation": f"{factor.title()} factor update",
                "Total Time Seconds": total,
                "Average Time Seconds": total / count if count else np.nan,
                "Count": count,
            }
        )
    update_total = sum(factor_time_totals.values())
    update_count = sum(factor_counts.values())
    runtime_rows.extend(
        [
            {
                "Operation": "All factor updates",
                "Total Time Seconds": update_total,
                "Average Time Seconds": update_total / update_count
                if update_count
                else np.nan,
                "Count": update_count,
            },
            {
                "Operation": "Objective/loss computation",
                "Total Time Seconds": objective_time_total,
                "Average Time Seconds": objective_time_total / objective_count
                if objective_count
                else np.nan,
                "Count": objective_count,
            },
            {
                "Operation": "CP factor normalization",
                "Total Time Seconds": normalization_time_total,
                "Average Time Seconds": normalization_time_total / iterations
                if iterations
                else np.nan,
                "Count": iterations,
            },
        ]
    )

    return CPModel(
        pickup=A,
        dropoff=B,
        time_factor=C,
        month=T,
        loss_history=np.array(loss_history, dtype=np.float64),
        rank=rank,
        lambda_reg=lambda_reg,
        iterations=iterations,
        trace=OptimizationTrace(
            initial_objective=initial_objective,
            outer_history=outer_history,
            inner_history=inner_history,
            runtime_rows=runtime_rows,
        ),
    )


def linear_extrapolate_month_factor(month_factor):
    x = np.arange(month_factor.shape[0], dtype=np.float64)
    target_x = float(month_factor.shape[0])
    extrapolated = np.zeros(month_factor.shape[1], dtype=np.float32)
    for r in range(month_factor.shape[1]):
        slope, intercept = np.polyfit(x, month_factor[:, r], deg=1)
        extrapolated[r] = max(intercept + slope * target_x, 1e-8)
    return extrapolated


def linear_extrapolate_total(train_months, tensors):
    x = np.arange(len(train_months), dtype=np.float64)
    totals = np.array([tensors[m].total_trips for m in train_months], dtype=np.float64)
    slope, intercept = np.polyfit(x, totals, deg=1)
    return float(max(intercept + slope * len(train_months), 0.0))


def factor_sum_prediction(A, B, C, target_factor, scale):
    return (
        float(
            np.sum(A, axis=0)
            @ (np.sum(B, axis=0) * np.sum(C, axis=0) * target_factor)
        )
        * scale
    )


def time_totals_prediction(A, B, C, target_factor, scale):
    weights = np.sum(A, axis=0) * np.sum(B, axis=0) * target_factor
    return (C @ weights) * scale


def pickup_totals_prediction(A, B, C, target_factor, scale):
    weights = np.sum(B, axis=0) * np.sum(C, axis=0) * target_factor
    return (A @ weights) * scale


def dropoff_totals_prediction(A, B, C, target_factor, scale):
    weights = np.sum(A, axis=0) * np.sum(C, axis=0) * target_factor
    return (B @ weights) * scale


def block_predicted_total(model, target_factor, scale, block_name):
    block = BLOCKS[block_name]
    p_idx = block["pickup_ids"] - 1
    d_idx = block["dropoff_ids"] - 1
    weights = (
        model.pickup[p_idx].sum(axis=0)
        * model.dropoff[d_idx].sum(axis=0)
        * model.time_factor.sum(axis=0)
        * target_factor
    )
    return float(weights.sum() * scale)


def block_predicted_sq(model, target_factor, scale, block_name):
    block = BLOCKS[block_name]
    p_idx = block["pickup_ids"] - 1
    d_idx = block["dropoff_ids"] - 1
    A = model.pickup[p_idx]
    B = model.dropoff[d_idx]
    C = model.time_factor * target_factor.reshape(1, -1)
    gram = (A.T @ A) * (B.T @ B) * (C.T @ C)
    return float(np.sum(gram)) * scale * scale


def block_actual_arrays(monthly, block_name):
    mask = block_masks_for_month(monthly)[block_name]
    return monthly.values[mask], mask


def prediction_metrics(result, batch_size):
    pred = result.predicted
    actual = result.actual
    pred_at_actual = pred["pred_at_actual_nnz"]
    actual_values = actual.values.astype(np.float64)
    actual_sq = float(np.sum(actual_values * actual_values))
    pred_sq = pred["predicted_sq"]
    cross = float(np.dot(actual_values, pred_at_actual))
    sse = max(pred_sq + actual_sq - 2.0 * cross, 0.0)
    mae = (
        pred["predicted_total"]
        - float(pred_at_actual.sum())
        + float(np.abs(pred_at_actual - actual_values).sum())
    ) / TENSOR_SIZE
    rmse = float(np.sqrt(sse / TENSOR_SIZE))
    rel = float(np.sqrt(sse) / np.sqrt(actual_sq)) if actual_sq else np.nan
    diff = pred["predicted_total"] - actual.total_trips
    return {
        "experiment": result.name,
        "target_month": result.target_month,
        "relative_error": rel,
        "mae_all_entries": mae,
        "rmse_all_entries": rmse,
        "predicted_total_trips": pred["predicted_total"],
        "actual_total_trips": actual.total_trips,
        "total_trip_error": diff,
        "total_absolute_pct_error": abs(safe_pct(diff, actual.total_trips)),
        "total_signed_pct_error": safe_pct(diff, actual.total_trips),
    }


def block_error_rows(result):
    rows = []
    actual = result.actual
    pred_at_actual_all = result.predicted["pred_at_actual_nnz"]
    for block_name, block_info in BLOCKS.items():
        values, mask = block_actual_arrays(actual, block_name)
        pred_values = pred_at_actual_all[mask]
        p_total = block_predicted_total(
            result.model,
            result.predicted["target_factor"],
            result.train_scale * result.calibration_scale,
            block_name,
        )
        p_sq = block_predicted_sq(
            result.model,
            result.predicted["target_factor"],
            result.train_scale * result.calibration_scale,
            block_name,
        )
        a_total = float(values.sum())
        a_sq = float(np.sum(values.astype(np.float64) ** 2))
        cross = float(np.dot(values.astype(np.float64), pred_values))
        sse = max(p_sq + a_sq - 2.0 * cross, 0.0)
        block_entries = (
            len(block_info["pickup_ids"]) * len(block_info["dropoff_ids"]) * N_TIME
        )
        mae = (
            p_total - float(pred_values.sum()) + float(np.abs(pred_values - values).sum())
        ) / block_entries
        err = p_total - a_total
        rows.append(
            {
                "experiment": result.name,
                "target_month": result.target_month,
                "block": block_name,
                "block_label": block_info["label"],
                "block_shape": str(
                    (len(block_info["pickup_ids"]), len(block_info["dropoff_ids"]), N_TIME)
                ),
                "predicted_total_trips": p_total,
                "actual_total_trips": a_total,
                "total_trip_error": err,
                "absolute_pct_error": abs(safe_pct(err, a_total)),
                "signed_pct_error": safe_pct(err, a_total),
                "relative_error": float(np.sqrt(sse) / np.sqrt(a_sq)) if a_sq else np.nan,
                "mae_all_entries": mae,
                "rmse_all_entries": float(np.sqrt(sse / block_entries)),
            }
        )
    return rows


def time_error_rows(result):
    predicted = result.predicted["time_totals"]
    actual = np.bincount(
        result.actual.time_index, weights=result.actual.values, minlength=N_TIME
    )
    rows = []
    for t in range(N_TIME):
        error = float(predicted[t] - actual[t])
        rows.append(
            {
                "experiment": result.name,
                "target_month": result.target_month,
                "time_index": t,
                "day": (t // 24) + 1,
                "hour": t % 24,
                "predicted_total_trips": float(predicted[t]),
                "actual_total_trips": float(actual[t]),
                "total_trip_error": error,
                "absolute_pct_error": abs(safe_pct(error, float(actual[t]))),
                "signed_pct_error": safe_pct(error, float(actual[t])),
            }
        )
    return rows


def time_wape(time_errors, experiment):
    data = time_errors[time_errors["experiment"] == experiment]
    denom = float(data["actual_total_trips"].sum())
    return 100.0 * float(data["total_trip_error"].abs().sum()) / denom if denom else np.nan


def validation_passed(metrics, block_errors, time_errors, args):
    checks = []
    for row in metrics.itertuples(index=False):
        checks.append(
            (
                f"{row.experiment} total APE",
                row.total_absolute_pct_error,
                args.max_total_ape,
                row.total_absolute_pct_error <= args.max_total_ape,
            )
        )
        checks.append(
            (
                f"{row.experiment} tensor relative error",
                row.relative_error,
                args.max_relative_error,
                row.relative_error <= args.max_relative_error,
            )
        )
        t_wape = time_wape(time_errors, row.experiment)
        checks.append(
            (
                f"{row.experiment} time-step WAPE",
                t_wape,
                args.max_time_wape,
                t_wape <= args.max_time_wape,
            )
        )
        primary = block_errors[
            (block_errors["experiment"] == row.experiment)
            & (block_errors["block"].isin(["A", "B", "C"]))
        ]
        primary_max = float(primary["absolute_pct_error"].max())
        checks.append(
            (
                f"{row.experiment} max primary block APE",
                primary_max,
                args.max_primary_block_ape,
                primary_max <= args.max_primary_block_ape,
            )
        )
    return pd.DataFrame(checks, columns=["check", "value", "threshold", "passed"])


def fit_and_predict(name, train_months, target_month, tensors, args):
    train = build_training_sparse(train_months, tensors)
    model = fit_nonnegative_cp_sparse(
        train,
        rank=args.rank,
        iterations=args.iterations,
        lambda_reg=args.lambda_reg,
        seed=args.seed,
        label=name,
        batch_size=args.batch_size,
        objective_every=args.objective_every,
    )
    target_factor = linear_extrapolate_month_factor(model.month)
    base_total = factor_sum_prediction(
        model.pickup, model.dropoff, model.time_factor, target_factor, train.value_scale
    )
    target_total = linear_extrapolate_total(train_months, tensors)
    calibration_scale = target_total / base_total if base_total > 0 and target_total > 0 else 1.0
    output_scale = train.value_scale * calibration_scale
    actual = tensors.get(target_month)
    pred_at_actual = (
        sparse_prediction_values_3d(
            actual,
            model.pickup,
            model.dropoff,
            model.time_factor,
            target_factor,
            output_scale,
            args.batch_size,
        )
        if actual is not None
        else np.array([], dtype=np.float64)
    )
    predicted = {
        "target_factor": target_factor,
        "predicted_total": factor_sum_prediction(
            model.pickup, model.dropoff, model.time_factor, target_factor, output_scale
        ),
        "predicted_sq": cp_squared_norm_3d(
            model.pickup, model.dropoff, model.time_factor, target_factor, output_scale
        ),
        "time_totals": time_totals_prediction(
            model.pickup, model.dropoff, model.time_factor, target_factor, output_scale
        ),
        "pickup_totals": pickup_totals_prediction(
            model.pickup, model.dropoff, model.time_factor, target_factor, output_scale
        ),
        "dropoff_totals": dropoff_totals_prediction(
            model.pickup, model.dropoff, model.time_factor, target_factor, output_scale
        ),
        "pred_at_actual_nnz": pred_at_actual,
    }
    return PredictionResult(
        name=name,
        train_months=list(train_months),
        target_month=target_month,
        predicted=predicted,
        actual=actual,
        model=model,
        train_scale=train.value_scale,
        calibration_scale=calibration_scale,
        target_total=target_total,
    )


def counterfactual_tables(result, names, output_dir):
    actual = result.actual
    pred = result.predicted
    block_rows = []
    for block_name, block_info in BLOCKS.items():
        values, _ = block_actual_arrays(actual, block_name)
        p_total = block_predicted_total(
            result.model,
            pred["target_factor"],
            result.train_scale * result.calibration_scale,
            block_name,
        )
        a_total = float(values.sum())
        impact = p_total - a_total
        block_rows.append(
            {
                "block": block_name,
                "block_label": block_info["label"],
                "predicted_without_pricing": p_total,
                "observed_with_pricing": a_total,
                "estimated_impact_pred_minus_obs": impact,
                "estimated_pct_reduction": safe_pct(impact, p_total),
            }
        )
    block_df = pd.DataFrame(block_rows)
    block_df.to_csv(output_dir / "february_counterfactual_block_impact.csv", index=False)

    observed_time = np.bincount(actual.time_index, weights=actual.values, minlength=N_TIME)
    time_df = pd.DataFrame(
        {
            "time_index": np.arange(N_TIME),
            "day": np.arange(N_TIME) // 24 + 1,
            "hour": np.arange(N_TIME) % 24,
            "predicted_without_pricing": pred["time_totals"],
            "observed_with_pricing": observed_time,
        }
    )
    time_df["estimated_impact_pred_minus_obs"] = (
        time_df["predicted_without_pricing"] - time_df["observed_with_pricing"]
    )
    time_df["estimated_pct_reduction"] = (
        100.0
        * time_df["estimated_impact_pred_minus_obs"]
        / time_df["predicted_without_pricing"].replace(0, np.nan)
    )
    time_df.to_csv(output_dir / "february_counterfactual_time_impact.csv", index=False)

    observed_pickup = np.bincount(actual.pickup, weights=actual.values, minlength=N_ZONES)
    observed_dropoff = np.bincount(actual.dropoff, weights=actual.values, minlength=N_ZONES)
    pickup = pd.DataFrame(
        {
            "LocationID": LOCATION_IDS,
            "zone_name": [names.get(int(x), f"LocationID {x}") for x in LOCATION_IDS],
            "predicted_without_pricing": pred["pickup_totals"],
            "observed_with_pricing": observed_pickup,
        }
    )
    pickup["estimated_impact_pred_minus_obs"] = (
        pickup["predicted_without_pricing"] - pickup["observed_with_pricing"]
    )
    pickup["inside_crz"] = pickup["LocationID"].isin(CRZ_LOCATION_SET)
    pickup.to_csv(output_dir / "february_counterfactual_pickup_zone_impact.csv", index=False)

    dropoff = pd.DataFrame(
        {
            "LocationID": LOCATION_IDS,
            "zone_name": [names.get(int(x), f"LocationID {x}") for x in LOCATION_IDS],
            "predicted_without_pricing": pred["dropoff_totals"],
            "observed_with_pricing": observed_dropoff,
        }
    )
    dropoff["estimated_impact_pred_minus_obs"] = (
        dropoff["predicted_without_pricing"] - dropoff["observed_with_pricing"]
    )
    dropoff["inside_crz"] = dropoff["LocationID"].isin(CRZ_LOCATION_SET)
    dropoff.to_csv(output_dir / "february_counterfactual_dropoff_zone_impact.csv", index=False)
    return block_df, time_df, pickup, dropoff


def optimization_tables(results, output_dir):
    outer_rows = []
    inner_rows = []
    runtime_rows = []
    for result in results:
        for row in result.model.trace.outer_history:
            enriched = {
                "experiment": result.name,
                "target_month": result.target_month,
                "train_months": ",".join(result.train_months),
                "training_shape": str((N_ZONES, N_ZONES, N_TIME, len(result.train_months))),
                "cp_rank": result.model.rank,
                "lambda_reg": result.model.lambda_reg,
            }
            enriched.update(row)
            outer_rows.append(enriched)
        for row in result.model.trace.inner_history:
            enriched = {
                "experiment": result.name,
                "target_month": result.target_month,
                "inner_steps_per_outer_iteration": 4,
            }
            enriched.update(row)
            inner_rows.append(enriched)
        for row in result.model.trace.runtime_rows:
            enriched = {
                "Experiment": result.name,
                "Target Month": result.target_month,
                "Operation": row["Operation"],
                "Total Time Seconds": row["Total Time Seconds"],
                "Average Time Seconds": row["Average Time Seconds"],
                "Count": row["Count"],
            }
            runtime_rows.append(enriched)

    outer_df = pd.DataFrame(outer_rows)
    inner_df = pd.DataFrame(inner_rows)
    runtime_by_experiment = pd.DataFrame(runtime_rows)
    summary_rows = []
    for op, data in runtime_by_experiment.groupby("Operation", sort=False):
        total = float(data["Total Time Seconds"].sum())
        count = int(data["Count"].sum())
        summary_rows.append(
            {
                "Operation": op,
                "Total Time Seconds": total,
                "Average Time Seconds": total / count if count else np.nan,
                "Count": count,
            }
        )
    runtime_summary = pd.DataFrame(summary_rows)
    outer_df.to_csv(output_dir / "optimization_outer_loop_trace.csv", index=False)
    inner_df.to_csv(output_dir / "optimization_inner_loop_trace.csv", index=False)
    runtime_by_experiment.to_csv(
        output_dir / "optimization_runtime_by_experiment.csv", index=False
    )
    runtime_summary.to_csv(output_dir / "optimization_runtime_summary.csv", index=False)
    return outer_df, inner_df, runtime_summary


def plot_outer_loop_loss(outer_df, output_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    for experiment, data in outer_df.groupby("experiment", sort=False):
        ordered = data.sort_values("iteration").dropna(subset=["objective"])
        ax.plot(ordered["iteration"], ordered["objective"], lw=2.0, label=experiment)
    ax.set_title("Outer-loop objective decrease")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Objective / training loss")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "outer_loop_loss.png", dpi=220)
    plt.close(fig)


def plot_inner_loop_loss(inner_df, outer_df, output_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    for experiment, data in outer_df.groupby("experiment", sort=False):
        ordered = data.sort_values("iteration").dropna(subset=["objective"]).copy()
        ordered = ordered[ordered["iteration"] > 0]
        ax.plot(
            ordered["iteration"] * 4,
            ordered["objective"],
            lw=1.5,
            label=experiment,
        )
    ax.set_title("Inner-loop objective decrease")
    ax.set_xlabel("Inner-loop factor-update step")
    ax.set_ylabel("Objective / training loss")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "inner_loop_loss.png", dpi=220)
    plt.close(fig)


def plot_time_series(backtests, output_dir):
    fig, axes = plt.subplots(len(backtests), 1, figsize=(13, 4 * len(backtests)), sharex=True)
    if len(backtests) == 1:
        axes = [axes]
    x = np.arange(N_TIME)
    for ax, result in zip(axes, backtests):
        observed = np.bincount(
            result.actual.time_index, weights=result.actual.values, minlength=N_TIME
        )
        ax.plot(x, result.predicted["time_totals"], lw=1.5, label="Predicted")
        ax.plot(x, observed, lw=1.2, alpha=0.8, label="Observed")
        ax.set_title(f"{result.target_month}: predicted vs observed time-series trips")
        ax.set_ylabel("Trips")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
    axes[-1].set_xlabel("Time index, first 28 days")
    fig.tight_layout()
    fig.savefig(output_dir / "time_series_predicted_vs_observed.png", dpi=200)
    plt.close(fig)


def plot_time_impact(time_df, output_dir):
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(
        time_df["time_index"],
        time_df["estimated_impact_pred_minus_obs"],
        lw=1.5,
        color="#d62728",
    )
    ax.axhline(0, color="black", lw=1)
    ax.set_title("February estimated congestion-pricing impact by time step")
    ax.set_xlabel("Time index, first 28 days")
    ax.set_ylabel("Predicted without pricing - observed with pricing")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "time_step_impact.png", dpi=200)
    plt.close(fig)


def plot_block_impact(block_df, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [BLOCK_COLORS[b] for b in block_df["block"]]
    ax.bar(block_df["block"], block_df["estimated_impact_pred_minus_obs"], color=colors)
    ax.axhline(0, color="black", lw=1)
    ax.set_title("February estimated impact by tensor block")
    ax.set_xlabel("Tensor block")
    ax.set_ylabel("Predicted without pricing - observed with pricing")
    fig.tight_layout()
    fig.savefig(output_dir / "block_level_impact.png", dpi=200)
    plt.close(fig)


def plot_sparsity_and_distribution(tensor_summary, tensors, output_dir):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(tensor_summary["month"], tensor_summary["sparsity_pct"], color="#4c78a8")
    ax.set_title("672-time tensor sparsity by month")
    ax.set_ylabel("Sparsity %")
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(output_dir / "tensor_sparsity_by_month.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
    axes = axes.ravel()
    for ax, month in zip(axes, MONTH_FILES):
        values = tensors[month].values
        ax.hist(values, bins=50, log=True, color="#4c78a8", alpha=0.85)
        ax.set_title(month)
        ax.set_xlabel("Nonzero tensor value")
    axes[0].set_ylabel("Entries, log scale")
    axes[3].set_ylabel("Entries, log scale")
    fig.suptitle("Distribution of nonzero 672-time tensor values")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_dir / "tensor_nonzero_distribution.png", dpi=200)
    plt.close(fig)


def write_summary(
    output_dir,
    args,
    tensor_summary,
    metrics,
    validation,
    feb_result,
    feb_block,
    feb_time,
    runtime_summary,
):
    lines = [
        "NYC congestion-pricing tensor completion with 672 chronological time steps",
        "",
        "Tensor definition:",
        "  X(i,j,t) = trips from pickup LocationID i to dropoff LocationID j during chronological hour t.",
        f"  Monthly tensor shape: {TENSOR_SHAPE}",
        f"  Time axis: first {FIRST_N_DAYS} days x 24 hours = {N_TIME} time steps.",
        "  Month-length handling: Option B, crop every month to the first 28 days.",
        "",
        "CP model:",
        f"  Rank: {args.rank}",
        f"  Outer-loop iterations: {args.iterations}",
        "  Inner loop: one multiplicative update for pickup, dropoff, time, and month per outer iteration.",
        f"  Regularization lambda: {args.lambda_reg}",
        "",
        "Backtest metrics:",
        metrics.to_string(index=False),
        "",
        "Validation checks:",
        validation.to_string(index=False),
        "",
        "Runtime summary:",
        runtime_summary.to_string(index=False),
        "",
    ]
    if feb_result is not None:
        impact = feb_result.predicted["predicted_total"] - feb_result.actual.total_trips
        lines.extend(
            [
                "February counterfactual:",
                f"  Predicted February without pricing: {feb_result.predicted['predicted_total']:,.0f}",
                f"  Observed February with pricing: {feb_result.actual.total_trips:,.0f}",
                f"  Estimated impact = predicted - observed: {impact:,.0f}",
                f"  Estimated percent reduction: {safe_pct(impact, feb_result.predicted['predicted_total']):.2f}%",
                "",
                "Block impacts:",
                feb_block.to_string(index=False),
                "",
                "Top time-step impacts by absolute value:",
                feb_time.assign(
                    abs_impact=feb_time["estimated_impact_pred_minus_obs"].abs()
                )
                .sort_values("abs_impact", ascending=False)
                .head(10)
                .to_string(index=False),
            ]
        )
    else:
        lines.append("February counterfactual was not run because validation failed.")
    (output_dir / "research_summary_672time.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main():
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    require_parquet_engine()
    paths = resolve_parquet_paths(args.data_dir)
    lookup = load_zone_lookup(args.zone_lookup, output_dir)
    names = zone_name_map(lookup)

    tensors = {}
    tensor_rows = []
    block_rows = []
    block_time_rows = []
    for month in MONTH_FILES:
        print(f"Loading first {FIRST_N_DAYS} days of {month}: {paths[month]}")
        tensors[month] = build_monthly_sparse_tensor(month, paths[month])
        tensor_rows.append(monthly_tensor_summary(tensors[month]))
        rows, time_rows = monthly_block_summaries(tensors[month])
        block_rows.extend(rows)
        block_time_rows.extend(time_rows)

    tensor_summary = pd.DataFrame(tensor_rows)
    block_summary = pd.DataFrame(block_rows)
    block_time = pd.DataFrame(block_time_rows)
    tensor_summary.to_csv(output_dir / "monthly_tensor_summary_672time.csv", index=False)
    block_summary.to_csv(output_dir / "monthly_block_summary_672time.csv", index=False)
    block_time.to_csv(output_dir / "monthly_block_time_totals_672time.csv", index=False)
    plot_sparsity_and_distribution(tensor_summary, tensors, output_dir)

    backtest_dec = fit_and_predict(
        "backtest_december",
        ["2024-09", "2024-10", "2024-11"],
        "2024-12",
        tensors,
        args,
    )
    backtest_jan = fit_and_predict(
        "backtest_january",
        ["2024-09", "2024-10", "2024-11", "2024-12"],
        "2025-01",
        tensors,
        args,
    )
    backtests = [backtest_dec, backtest_jan]

    metrics = pd.DataFrame([prediction_metrics(r, args.batch_size) for r in backtests])
    block_errors = pd.DataFrame([row for r in backtests for row in block_error_rows(r)])
    time_errors = pd.DataFrame([row for r in backtests for row in time_error_rows(r)])
    validation = validation_passed(metrics, block_errors, time_errors, args)

    metrics.to_csv(output_dir / "backtest_metrics_672time.csv", index=False)
    block_errors.to_csv(output_dir / "backtest_block_errors_672time.csv", index=False)
    time_errors.to_csv(output_dir / "backtest_time_errors_672time.csv", index=False)
    validation.to_csv(output_dir / "validation_checks_672time.csv", index=False)

    run_counterfactual = True
    feb_result = None
    feb_block = feb_time = feb_pickup = feb_dropoff = None
    if run_counterfactual:
        feb_result = fit_and_predict(
            "february_counterfactual",
            ["2024-09", "2024-10", "2024-11", "2024-12"],
            "2025-02",
            tensors,
            args,
        )
        feb_block, feb_time, feb_pickup, feb_dropoff = counterfactual_tables(
            feb_result, names, output_dir
        )

    model_results = backtests + ([feb_result] if feb_result is not None else [])
    outer_df, inner_df, runtime_summary = optimization_tables(model_results, output_dir)
    plot_outer_loop_loss(outer_df, output_dir)
    plot_inner_loop_loss(inner_df, outer_df, output_dir)
    plot_time_series(backtests, output_dir)
    if feb_result is not None:
        plot_time_impact(feb_time, output_dir)
        plot_block_impact(feb_block, output_dir)

    write_summary(
        output_dir,
        args,
        tensor_summary,
        metrics,
        validation,
        feb_result,
        feb_block,
        feb_time,
        runtime_summary,
    )

    print("")
    print("672-time tensor summary")
    print(tensor_summary.to_string(index=False))
    print("")
    print("Backtest metrics")
    print(metrics.to_string(index=False))
    print("")
    print("Validation checks")
    print(validation.to_string(index=False))
    print("")
    print(f"Saved 672-time outputs to: {output_dir}")


if __name__ == "__main__":
    main()
