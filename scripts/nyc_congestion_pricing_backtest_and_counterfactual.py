#!/usr/bin/env python3
"""
Backtest and counterfactual analysis for NYC congestion-pricing taxi tensors.

Tensor:
    pickup TLC LocationID x dropoff TLC LocationID x pickup hour of day

Entry:
    X(i, j, h) = taxi trips from pickup LocationID i to dropoff LocationID j
                 during pickup hour h.

Workflow:
    1. Backtest December 2024 using September-November 2024.
    2. Backtest January 2025 using September-December 2024.
    3. If validation passes configurable thresholds, estimate February 2025
       without congestion pricing using September-December 2024.

Method:
    Nonnegative CP factorization of a 4-way tensor:
        pickup x dropoff x hour x month

    Observed training tensors are converted to average daily trip rates. The CP
    month factors are extrapolated linearly to the target month. The target
    total is calibrated to a linear trend in training-month daily totals.

Run:
    python nyc_congestion_pricing_backtest_and_counterfactual.py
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

DAYS_IN_MONTH = {
    "2024-09": 30,
    "2024-10": 31,
    "2024-11": 30,
    "2024-12": 31,
    "2025-01": 31,
    "2025-02": 28,
}

REQUIRED_COLUMNS = ["tpep_pickup_datetime", "PULocationID", "DOLocationID"]

LOCATION_IDS = np.arange(1, 266, dtype=np.int64)
N_ZONES = len(LOCATION_IDS)
N_HOURS = 24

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
TLC_ZONE_LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"


@dataclass
class TensorData:
    month: str
    tensor: np.ndarray
    raw_rows: int
    valid_rows: int
    dropped_rows: int


@dataclass
class OptimizationTrace:
    initial_objective: float
    outer_history: list[dict]
    inner_history: list[dict]
    runtime_rows: list[dict]
    total_training_time: float


@dataclass
class CPModel:
    pickup: np.ndarray
    dropoff: np.ndarray
    hour: np.ndarray
    month: np.ndarray
    loss_history: np.ndarray
    rank: int
    lambda_reg: float
    iterations: int
    optimization_trace: OptimizationTrace


@dataclass
class PredictionResult:
    name: str
    train_months: list[str]
    target_month: str
    predicted: np.ndarray
    actual: np.ndarray | None
    model: CPModel
    train_scale: float
    target_total: float


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Backtest tensor factorization before February counterfactual."
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "nyc_congestion_pricing_backtest_outputs",
    )
    parser.add_argument("--zone-lookup", type=Path, default=None)
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--lambda-reg", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max-total-ape", type=float, default=15.0)
    parser.add_argument("--max-primary-block-ape", type=float, default=25.0)
    parser.add_argument("--max-hourly-wape", type=float, default=25.0)
    parser.add_argument("--max-relative-error", type=float, default=0.95)
    parser.add_argument(
        "--force-counterfactual",
        action="store_true",
        help="Run February counterfactual even if validation thresholds fail.",
    )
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


def build_monthly_tensor(month, parquet_path):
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
    end = start + pd.offsets.MonthBegin(1)
    clean = clean[
        (clean["pickup_datetime"] >= start) & (clean["pickup_datetime"] < end)
    ].copy()
    clean["PULocationID"] = clean["PULocationID"].astype(int)
    clean["DOLocationID"] = clean["DOLocationID"].astype(int)
    clean = clean[
        clean["PULocationID"].between(1, N_ZONES)
        & clean["DOLocationID"].between(1, N_ZONES)
    ].copy()
    clean["hour"] = clean["pickup_datetime"].dt.hour.astype(int)

    grouped = (
        clean.groupby(["PULocationID", "DOLocationID", "hour"], observed=True)
        .size()
        .reset_index(name="trip_count")
    )
    tensor = np.zeros((N_ZONES, N_ZONES, N_HOURS), dtype=np.float32)
    if len(grouped):
        tensor[
            grouped["PULocationID"].to_numpy(np.int64) - 1,
            grouped["DOLocationID"].to_numpy(np.int64) - 1,
            grouped["hour"].to_numpy(np.int64),
        ] = grouped["trip_count"].to_numpy(np.float32)
    return TensorData(
        month=month,
        tensor=tensor,
        raw_rows=raw_rows,
        valid_rows=len(clean),
        dropped_rows=raw_rows - len(clean),
    )


def cp_reconstruct_4d(A, B, C, T):
    return np.einsum("ir,jr,kr,mr->ijkm", A, B, C, T, optimize=True)


def cp_reconstruct_3d(A, B, C, t_factor):
    return np.einsum("ir,jr,kr,r->ijk", A, B, C, t_factor, optimize=True)


def regularized_loss(X, A, B, C, T, lambda_reg):
    pred = cp_reconstruct_4d(A, B, C, T)
    residual = pred - X
    data_loss = 0.5 * float(np.sum(residual * residual))
    reg_loss = 0.5 * lambda_reg * float(
        np.sum(A * A) + np.sum(B * B) + np.sum(C * C) + np.sum(T * T)
    )
    return data_loss + reg_loss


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


def fit_nonnegative_cp(X, rank, iterations, lambda_reg, seed, label):
    rng = np.random.default_rng(seed)
    I, J, K, M = X.shape
    A = rng.random((I, rank), dtype=np.float32) + 0.05
    B = rng.random((J, rank), dtype=np.float32) + 0.05
    C = rng.random((K, rank), dtype=np.float32) + 0.05
    T = rng.random((M, rank), dtype=np.float32) + 0.05
    A, B, C, T = normalize_cp(A, B, C, T)

    eps = 1e-8
    loss_history = []
    outer_history = []
    inner_history = []
    factor_time_totals = {
        "pickup": 0.0,
        "dropoff": 0.0,
        "hour": 0.0,
        "month": 0.0,
    }
    factor_counts = {name: 0 for name in factor_time_totals}
    objective_time_total = 0.0
    objective_count = 0
    normalization_time_total = 0.0
    total_training_start = time.perf_counter()

    objective_start = time.perf_counter()
    initial_objective = regularized_loss(X, A, B, C, T, lambda_reg)
    objective_elapsed = time.perf_counter() - objective_start
    objective_time_total += objective_elapsed
    objective_count += 1
    latest_objective = initial_objective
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

    def record_factor_update(
        iteration,
        factor,
        factor_step,
        global_step,
        objective_before,
        update_seconds,
    ):
        nonlocal objective_time_total, objective_count
        objective_start = time.perf_counter()
        objective_after = regularized_loss(X, A, B, C, T, lambda_reg)
        objective_elapsed = time.perf_counter() - objective_start
        objective_time_total += objective_elapsed
        objective_count += 1
        inner_history.append(
            {
                "outer_iteration": iteration,
                "factor_update_step": factor_step,
                "global_inner_step": global_step,
                "factor": factor,
                "objective_before": objective_before,
                "objective_after": objective_after,
                "objective_change": objective_after - objective_before,
                "objective_reduction_pct_from_initial": safe_pct(
                    initial_objective - objective_after, initial_objective
                ),
                "update_time_seconds": update_seconds,
                "objective_compute_seconds": objective_elapsed,
            }
        )
        return objective_after

    for iteration in range(1, iterations + 1):
        outer_start = time.perf_counter()
        global_inner_offset = (iteration - 1) * 4

        update_start = time.perf_counter()
        gram_B = B.T @ B
        gram_C = C.T @ C
        gram_T = T.T @ T
        numerator = np.einsum("ijkm,jr,kr,mr->ir", X, B, C, T, optimize=True)
        denominator = A @ (gram_B * gram_C * gram_T) + lambda_reg * A + eps
        A *= numerator / denominator
        update_seconds = time.perf_counter() - update_start
        factor_time_totals["pickup"] += update_seconds
        factor_counts["pickup"] += 1
        latest_objective = record_factor_update(
            iteration,
            "pickup",
            1,
            global_inner_offset + 1,
            latest_objective,
            update_seconds,
        )

        update_start = time.perf_counter()
        gram_A = A.T @ A
        gram_C = C.T @ C
        gram_T = T.T @ T
        numerator = np.einsum("ijkm,ir,kr,mr->jr", X, A, C, T, optimize=True)
        denominator = B @ (gram_A * gram_C * gram_T) + lambda_reg * B + eps
        B *= numerator / denominator
        update_seconds = time.perf_counter() - update_start
        factor_time_totals["dropoff"] += update_seconds
        factor_counts["dropoff"] += 1
        latest_objective = record_factor_update(
            iteration,
            "dropoff",
            2,
            global_inner_offset + 2,
            latest_objective,
            update_seconds,
        )

        update_start = time.perf_counter()
        gram_A = A.T @ A
        gram_B = B.T @ B
        gram_T = T.T @ T
        numerator = np.einsum("ijkm,ir,jr,mr->kr", X, A, B, T, optimize=True)
        denominator = C @ (gram_A * gram_B * gram_T) + lambda_reg * C + eps
        C *= numerator / denominator
        update_seconds = time.perf_counter() - update_start
        factor_time_totals["hour"] += update_seconds
        factor_counts["hour"] += 1
        latest_objective = record_factor_update(
            iteration,
            "hour",
            3,
            global_inner_offset + 3,
            latest_objective,
            update_seconds,
        )

        update_start = time.perf_counter()
        gram_A = A.T @ A
        gram_B = B.T @ B
        gram_C = C.T @ C
        numerator = np.einsum("ijkm,ir,jr,kr->mr", X, A, B, C, optimize=True)
        denominator = T @ (gram_A * gram_B * gram_C) + lambda_reg * T + eps
        T *= numerator / denominator
        update_seconds = time.perf_counter() - update_start
        factor_time_totals["month"] += update_seconds
        factor_counts["month"] += 1
        latest_objective = record_factor_update(
            iteration,
            "month",
            4,
            global_inner_offset + 4,
            latest_objective,
            update_seconds,
        )

        normalize_start = time.perf_counter()
        A, B, C, T = normalize_cp(A, B, C, T)
        normalization_time_total += time.perf_counter() - normalize_start
        objective_start = time.perf_counter()
        loss = regularized_loss(X, A, B, C, T, lambda_reg)
        objective_elapsed = time.perf_counter() - objective_start
        objective_time_total += objective_elapsed
        objective_count += 1
        latest_objective = loss
        loss_history.append(loss)
        outer_elapsed = time.perf_counter() - outer_start
        outer_history.append(
            {
                "iteration": iteration,
                "objective": loss,
                "normalized_objective": loss / initial_objective
                if initial_objective
                else np.nan,
                "objective_reduction_pct": safe_pct(
                    initial_objective - loss, initial_objective
                ),
                "iteration_time_seconds": outer_elapsed,
                "objective_compute_seconds": objective_elapsed,
            }
        )
        if iteration == 1 or iteration % 50 == 0 or iteration == iterations:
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
                row["iteration_time_seconds"] for row in outer_history if row["iteration"] > 0
            ),
            "Average Time Seconds": np.mean(
                [row["iteration_time_seconds"] for row in outer_history if row["iteration"] > 0]
            )
            if iterations
            else np.nan,
            "Count": iterations,
        },
    ]
    for factor in ["pickup", "dropoff", "hour", "month"]:
        total_time = factor_time_totals[factor]
        count = factor_counts[factor]
        runtime_rows.append(
            {
                "Operation": f"{factor.title()} factor update",
                "Total Time Seconds": total_time,
                "Average Time Seconds": total_time / count if count else np.nan,
                "Count": count,
            }
        )
    factor_update_total = sum(factor_time_totals.values())
    factor_update_count = sum(factor_counts.values())
    runtime_rows.extend(
        [
            {
                "Operation": "All factor updates",
                "Total Time Seconds": factor_update_total,
                "Average Time Seconds": factor_update_total / factor_update_count
                if factor_update_count
                else np.nan,
                "Count": factor_update_count,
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
        hour=C,
        month=T,
        loss_history=np.array(loss_history, dtype=np.float64),
        rank=rank,
        lambda_reg=lambda_reg,
        iterations=iterations,
        optimization_trace=OptimizationTrace(
            initial_objective=initial_objective,
            outer_history=outer_history,
            inner_history=inner_history,
            runtime_rows=runtime_rows,
            total_training_time=total_training_time,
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
    daily_totals = np.array(
        [tensors[m].tensor.sum() / DAYS_IN_MONTH[m] for m in train_months],
        dtype=np.float64,
    )
    slope, intercept = np.polyfit(x, daily_totals, deg=1)
    target_daily = max(intercept + slope * len(train_months), 0.0)
    return float(target_daily)


def fit_and_predict(name, train_months, target_month, tensors, args):
    train_daily = np.stack(
        [tensors[m].tensor / DAYS_IN_MONTH[m] for m in train_months], axis=3
    ).astype(np.float32)
    positive = train_daily[train_daily > 0]
    train_scale = float(np.percentile(positive, 99)) if positive.size else 1.0
    if not np.isfinite(train_scale) or train_scale <= 0:
        train_scale = 1.0
    train_scaled = train_daily / train_scale
    model = fit_nonnegative_cp(
        train_scaled,
        rank=args.rank,
        iterations=args.iterations,
        lambda_reg=args.lambda_reg,
        seed=args.seed,
        label=name,
    )
    target_factor = linear_extrapolate_month_factor(model.month)
    predicted_daily = cp_reconstruct_3d(
        model.pickup, model.dropoff, model.hour, target_factor
    )
    predicted = np.maximum(predicted_daily * train_scale * DAYS_IN_MONTH[target_month], 0)

    target_daily_total = linear_extrapolate_total(train_months, tensors)
    target_month_total = target_daily_total * DAYS_IN_MONTH[target_month]
    current_total = float(predicted.sum())
    if current_total > 0 and target_month_total > 0:
        predicted *= target_month_total / current_total

    actual = tensors[target_month].tensor if target_month in tensors else None
    return PredictionResult(
        name=name,
        train_months=list(train_months),
        target_month=target_month,
        predicted=predicted.astype(np.float32),
        actual=actual,
        model=model,
        train_scale=train_scale,
        target_total=target_month_total,
    )


def location_indices(location_ids):
    return np.asarray(location_ids, dtype=np.int64) - 1


def block_tensor(tensor, block_name):
    block = BLOCKS[block_name]
    return tensor[
        np.ix_(
            location_indices(block["pickup_ids"]),
            location_indices(block["dropoff_ids"]),
            np.arange(N_HOURS),
        )
    ]


def safe_pct(numer, denom):
    return 100.0 * numer / denom if denom else np.nan


def metric_row(name, target_month, predicted, actual):
    residual = predicted - actual
    actual_norm = float(np.linalg.norm(actual.ravel()))
    rel = float(np.linalg.norm(residual.ravel()) / actual_norm) if actual_norm else np.nan
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual * residual)))
    pred_total = float(predicted.sum())
    actual_total = float(actual.sum())
    diff = pred_total - actual_total
    return {
        "experiment": name,
        "target_month": target_month,
        "relative_error": rel,
        "mae_all_entries": mae,
        "rmse_all_entries": rmse,
        "predicted_total_trips": pred_total,
        "actual_total_trips": actual_total,
        "total_trip_error": diff,
        "total_absolute_pct_error": abs(safe_pct(diff, actual_total)),
        "total_signed_pct_error": safe_pct(diff, actual_total),
    }


def block_error_rows(name, target_month, predicted, actual):
    rows = []
    for block_name, block_info in BLOCKS.items():
        p = block_tensor(predicted, block_name)
        a = block_tensor(actual, block_name)
        r = p - a
        p_total = float(p.sum())
        a_total = float(a.sum())
        total_error = p_total - a_total
        rows.append(
            {
                "experiment": name,
                "target_month": target_month,
                "block": block_name,
                "block_label": block_info["label"],
                "predicted_total_trips": p_total,
                "actual_total_trips": a_total,
                "total_trip_error": total_error,
                "absolute_pct_error": abs(safe_pct(total_error, a_total)),
                "signed_pct_error": safe_pct(total_error, a_total),
                "relative_error": float(np.linalg.norm(r.ravel()) / np.linalg.norm(a.ravel()))
                if np.linalg.norm(a.ravel())
                else np.nan,
                "mae_all_entries": float(np.mean(np.abs(r))),
                "rmse_all_entries": float(np.sqrt(np.mean(r * r))),
            }
        )
    return rows


def hourly_error_rows(name, target_month, predicted, actual):
    p = predicted.sum(axis=(0, 1))
    a = actual.sum(axis=(0, 1))
    rows = []
    for hour in range(N_HOURS):
        error = float(p[hour] - a[hour])
        rows.append(
            {
                "experiment": name,
                "target_month": target_month,
                "hour": hour,
                "predicted_total_trips": float(p[hour]),
                "actual_total_trips": float(a[hour]),
                "total_trip_error": error,
                "absolute_pct_error": abs(safe_pct(error, float(a[hour]))),
                "signed_pct_error": safe_pct(error, float(a[hour])),
            }
        )
    return rows


def hourly_wape(hourly_df, experiment):
    data = hourly_df[hourly_df["experiment"] == experiment]
    return 100.0 * data["total_trip_error"].abs().sum() / data["actual_total_trips"].sum()


def save_training_loss_history(results, output_dir):
    rows = []
    for result in results:
        losses = np.asarray(result.model.loss_history, dtype=np.float64)
        if len(losses) == 0:
            continue
        initial = float(losses[0])
        for iteration, objective in enumerate(losses, start=1):
            objective = float(objective)
            rows.append(
                {
                    "experiment": result.name,
                    "target_month": result.target_month,
                    "iteration": iteration,
                    "objective": objective,
                    "normalized_objective": objective / initial if initial else np.nan,
                    "objective_decrease_pct": safe_pct(initial - objective, initial),
                }
            )
    loss_df = pd.DataFrame(rows)
    loss_df.to_csv(output_dir / "training_loss_history.csv", index=False)
    return loss_df


def optimization_outer_rows(result):
    rows = []
    trace = result.model.optimization_trace
    for row in trace.outer_history:
        enriched = {
            "experiment": result.name,
            "target_month": result.target_month,
            "train_months": ",".join(result.train_months),
            "cp_rank": result.model.rank,
            "lambda_reg": result.model.lambda_reg,
            "outer_iterations_configured": result.model.iterations,
        }
        enriched.update(row)
        rows.append(enriched)
    return rows


def optimization_inner_rows(result):
    rows = []
    trace = result.model.optimization_trace
    for row in trace.inner_history:
        enriched = {
            "experiment": result.name,
            "target_month": result.target_month,
            "train_months": ",".join(result.train_months),
            "cp_rank": result.model.rank,
            "lambda_reg": result.model.lambda_reg,
            "inner_steps_per_outer_iteration": 4,
        }
        enriched.update(row)
        rows.append(enriched)
    return rows


def optimization_runtime_rows(result):
    rows = []
    for row in result.model.optimization_trace.runtime_rows:
        enriched = {
            "Experiment": result.name,
            "Target Month": result.target_month,
            "Operation": row["Operation"],
            "Total Time Seconds": row["Total Time Seconds"],
            "Average Time Seconds": row["Average Time Seconds"],
            "Count": row["Count"],
        }
        rows.append(enriched)
    return rows


def aggregate_runtime_summary(runtime_detail):
    rows = []
    for operation, data in runtime_detail.groupby("Operation", sort=False):
        total = float(data["Total Time Seconds"].sum())
        count = int(data["Count"].sum())
        rows.append(
            {
                "Operation": operation,
                "Total Time Seconds": total,
                "Average Time Seconds": total / count if count else np.nan,
                "Count": count,
            }
        )
    return pd.DataFrame(rows)


def plot_outer_loop_loss(outer_df, optimization_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    for experiment, data in outer_df.groupby("experiment", sort=False):
        ordered = data.sort_values("iteration")
        ax.plot(
            ordered["iteration"],
            ordered["objective"],
            lw=2.2,
            label=experiment.replace("_", " ").title(),
        )
    ax.set_title("Outer-loop objective decrease")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Objective / training loss")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(optimization_dir / "outer_loop_loss.png", dpi=220)
    plt.close(fig)


def plot_inner_loop_loss(inner_df, optimization_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    for experiment, data in inner_df.groupby("experiment", sort=False):
        ordered = data.sort_values("global_inner_step")
        ax.plot(
            ordered["global_inner_step"],
            ordered["objective_after"],
            lw=1.8,
            label=experiment.replace("_", " ").title(),
        )
    ax.set_title("Inner-loop objective decrease")
    ax.set_xlabel("Inner-loop factor-update step")
    ax.set_ylabel("Objective / training loss")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(optimization_dir / "inner_loop_loss.png", dpi=220)
    plt.close(fig)


def write_optimization_summary(results, outer_df, inner_df, runtime_summary, args, optimization_dir):
    lines = [
        "Optimization summary for congestion-pricing tensor completion",
        "",
        "Algorithm steps:",
        "1. Build a 4-way training tensor: pickup x dropoff x hour x month.",
        "2. Initialize nonnegative CP factor matrices for pickup, dropoff, hour, and month.",
        "3. Run multiplicative nonnegative CP updates.",
        "4. One outer-loop iteration updates pickup, then dropoff, then hour, then month.",
        "5. Normalize CP factors after each outer loop and record the regularized objective.",
        "6. Extrapolate the month factor and calibrate predicted totals after fitting.",
        "",
        "CP rank:",
        f"  CP rank used: {args.rank}",
        "  Rank status: user-configurable.",
        "  Code location: parse_args() defines --rank with default=12; fit_and_predict() passes args.rank into fit_nonnegative_cp().",
        "  Reason used: rank 12 is a moderate low-rank default. It captures dominant pickup, dropoff, hour, and month patterns while keeping the sparse taxi tensor fit stable and computationally manageable.",
        "",
        "Outer-loop structure:",
        "  One outer loop is one full cycle over all four factor matrices.",
        "  Update order: pickup -> dropoff -> hour -> month.",
        "",
        "Inner-loop structure:",
        "  The current implementation uses one multiplicative update per factor per outer loop.",
        "  Therefore, there are 4 recorded inner factor-update steps per outer-loop iteration.",
        "  Objective before and after each factor update is saved in optimization_inner_loop_trace.csv.",
        "",
        "Per-experiment outer-loop results:",
    ]

    for result in results:
        data = outer_df[outer_df["experiment"] == result.name].sort_values("iteration")
        initial = float(data.iloc[0]["objective"])
        final = float(data.iloc[-1]["objective"])
        reduction = safe_pct(initial - final, initial)
        iter_data = data[data["iteration"] > 0]
        total_outer = float(iter_data["iteration_time_seconds"].sum())
        avg_outer = float(iter_data["iteration_time_seconds"].mean())
        inner_steps = len(inner_df[inner_df["experiment"] == result.name])
        lines.extend(
            [
                f"  {result.name}:",
                f"    Target month: {result.target_month}",
                f"    Outer-loop iterations: {result.model.iterations}",
                f"    Inner factor-update steps: {inner_steps}",
                f"    Initial objective: {initial:.6e}",
                f"    Final objective: {final:.6e}",
                f"    Objective reduction: {reduction:.2f}%",
                f"    Total outer-loop runtime: {total_outer:.3f} seconds",
                f"    Average time per outer iteration: {avg_outer:.4f} seconds",
            ]
        )

    lines.extend(["", "Runtime breakdown:"])
    for row in runtime_summary.to_dict("records"):
        lines.append(
            f"  {row['Operation']}: total={row['Total Time Seconds']:.3f}s, "
            f"average={row['Average Time Seconds']:.5f}s, count={int(row['Count'])}"
        )

    lines.extend(
        [
            "",
            "Why the objective decreases:",
            "  Each multiplicative factor update holds the other three factors fixed and updates one nonnegative factor in the direction of lower regularized squared-error objective. The reported inner-loop trace evaluates the same objective after each pickup, dropoff, hour, and month update. The outer-loop trace reports the objective after the full update cycle and CP normalization. Because the update rule is designed for nonnegative CP fitting, the objective generally decreases rapidly early in training and then flattens as the factor matrices approach a local optimum.",
            "",
            "Generated files:",
            "  outer_loop_loss.png",
            "  inner_loop_loss.png",
            "  optimization_runtime_summary.csv",
            "  optimization_runtime_by_experiment.csv",
            "  optimization_outer_loop_trace.csv",
            "  optimization_inner_loop_trace.csv",
        ]
    )

    text = "\n".join(lines) + "\n"
    (optimization_dir / "optimization_summary.txt").write_text(text, encoding="utf-8")
    return text


def write_optimization_report(results, output_dir, args):
    optimization_dir = Path(__file__).resolve().parent / "optimization_analysis"
    optimization_dir.mkdir(parents=True, exist_ok=True)

    outer_df = pd.DataFrame(
        [row for result in results for row in optimization_outer_rows(result)]
    )
    inner_df = pd.DataFrame(
        [row for result in results for row in optimization_inner_rows(result)]
    )
    runtime_detail = pd.DataFrame(
        [row for result in results for row in optimization_runtime_rows(result)]
    )
    runtime_summary = aggregate_runtime_summary(runtime_detail)

    outer_df.to_csv(optimization_dir / "optimization_outer_loop_trace.csv", index=False)
    inner_df.to_csv(optimization_dir / "optimization_inner_loop_trace.csv", index=False)
    runtime_detail.to_csv(
        optimization_dir / "optimization_runtime_by_experiment.csv", index=False
    )
    runtime_summary.to_csv(
        optimization_dir / "optimization_runtime_summary.csv", index=False
    )

    plot_outer_loop_loss(outer_df, optimization_dir)
    plot_inner_loop_loss(inner_df, optimization_dir)
    write_optimization_summary(
        results, outer_df, inner_df, runtime_summary, args, optimization_dir
    )
    return optimization_dir


def validation_passed(metrics, block_errors, hourly_errors, args):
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
        h_wape = hourly_wape(hourly_errors, row.experiment)
        checks.append(
            (
                f"{row.experiment} hourly WAPE",
                h_wape,
                args.max_hourly_wape,
                h_wape <= args.max_hourly_wape,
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


def counterfactual_tables(result, names, output_dir):
    predicted = result.predicted
    observed = result.actual
    impact = predicted - observed

    block_rows = []
    for block_name, block_info in BLOCKS.items():
        p = block_tensor(predicted, block_name)
        a = block_tensor(observed, block_name)
        p_total = float(p.sum())
        a_total = float(a.sum())
        impact_total = p_total - a_total
        block_rows.append(
            {
                "block": block_name,
                "block_label": block_info["label"],
                "predicted_without_pricing": p_total,
                "observed_with_pricing": a_total,
                "estimated_impact_pred_minus_obs": impact_total,
                "estimated_pct_reduction": safe_pct(impact_total, p_total),
            }
        )
    block_df = pd.DataFrame(block_rows)
    block_df.to_csv(output_dir / "february_counterfactual_block_impact.csv", index=False)

    hourly = pd.DataFrame(
        {
            "hour": np.arange(N_HOURS),
            "predicted_without_pricing": predicted.sum(axis=(0, 1)),
            "observed_with_pricing": observed.sum(axis=(0, 1)),
            "estimated_impact_pred_minus_obs": impact.sum(axis=(0, 1)),
        }
    )
    hourly["estimated_pct_reduction"] = (
        100.0
        * hourly["estimated_impact_pred_minus_obs"]
        / hourly["predicted_without_pricing"].replace(0, np.nan)
    )
    hourly.to_csv(output_dir / "february_counterfactual_hourly_impact.csv", index=False)

    pickup = pd.DataFrame(
        {
            "LocationID": LOCATION_IDS,
            "zone_name": [names.get(int(x), f"LocationID {x}") for x in LOCATION_IDS],
            "predicted_without_pricing": predicted.sum(axis=(1, 2)),
            "observed_with_pricing": observed.sum(axis=(1, 2)),
            "estimated_impact_pred_minus_obs": impact.sum(axis=(1, 2)),
        }
    )
    pickup["inside_crz"] = pickup["LocationID"].isin(CRZ_LOCATION_SET)
    pickup.to_csv(output_dir / "february_counterfactual_pickup_zone_impact.csv", index=False)

    dropoff = pd.DataFrame(
        {
            "LocationID": LOCATION_IDS,
            "zone_name": [names.get(int(x), f"LocationID {x}") for x in LOCATION_IDS],
            "predicted_without_pricing": predicted.sum(axis=(0, 2)),
            "observed_with_pricing": observed.sum(axis=(0, 2)),
            "estimated_impact_pred_minus_obs": impact.sum(axis=(0, 2)),
        }
    )
    dropoff["inside_crz"] = dropoff["LocationID"].isin(CRZ_LOCATION_SET)
    dropoff.to_csv(output_dir / "february_counterfactual_dropoff_zone_impact.csv", index=False)

    endpoint = pickup[["LocationID", "zone_name", "inside_crz"]].copy()
    endpoint["pickup_impact"] = pickup["estimated_impact_pred_minus_obs"]
    endpoint["dropoff_impact"] = dropoff["estimated_impact_pred_minus_obs"]
    endpoint["combined_endpoint_impact"] = endpoint["pickup_impact"] + endpoint["dropoff_impact"]
    endpoint.to_csv(output_dir / "february_counterfactual_combined_zone_impact.csv", index=False)

    np.savez_compressed(
        output_dir / "february_counterfactual_tensors.npz",
        predicted_without_pricing=predicted,
        observed_with_pricing=observed,
        estimated_impact=impact,
        location_ids=LOCATION_IDS,
        hours=np.arange(N_HOURS, dtype=np.int64),
        crz_location_ids=CRZ_LOCATION_IDS,
    )
    return block_df, hourly, pickup, dropoff, endpoint


def plot_training_loss(results, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b"]
    summary_lines = []

    for idx, result in enumerate(results):
        losses = np.asarray(result.model.loss_history, dtype=np.float64)
        if len(losses) == 0:
            continue
        iterations = np.arange(1, len(losses) + 1)
        initial = float(losses[0])
        normalized = losses / initial if initial else np.full_like(losses, np.nan)
        decrease_pct = safe_pct(initial - float(losses[-1]), initial)
        color = colors[idx % len(colors)]
        label = result.name.replace("_", " ")

        axes[0].plot(iterations, losses, lw=2.2, color=color, label=label)
        axes[1].plot(iterations, normalized, lw=2.2, color=color, label=label)
        summary_lines.append(f"{label}: {decrease_pct:.1f}%")

    axes[0].set_title("Regularized Objective")
    axes[0].set_ylabel("Objective value, log scale")
    axes[0].set_yscale("log")

    axes[1].set_title("Function Decrease")
    axes[1].set_ylabel("Objective / initial objective, log scale")
    axes[1].set_yscale("log")
    if summary_lines:
        axes[1].text(
            0.98,
            0.97,
            "Final decrease\n" + "\n".join(summary_lines),
            transform=axes[1].transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85},
        )

    for ax in axes:
        ax.set_xlabel("Iteration")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9)

    fig.suptitle("Tensor Completion Training Loss / Function Decrease", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_dir / "figure_1_training_loss_curve.png", dpi=220)
    fig.savefig(output_dir / "figure_1_training_loss_curve_clear.png", dpi=220)
    plt.close(fig)


def plot_pred_vs_actual_totals(metrics, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(metrics))
    width = 0.35
    ax.bar(x - width / 2, metrics["predicted_total_trips"], width, label="Predicted", color="#4c78a8")
    ax.bar(x + width / 2, metrics["actual_total_trips"], width, label="Actual", color="#f58518")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics["target_month"])
    ax.set_title("Predicted vs Actual Monthly Total Trips")
    ax.set_ylabel("Trips")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "figure_2_predicted_vs_actual_monthly_totals.png", dpi=180)
    plt.close(fig)


def plot_error_by_block(block_errors, output_dir):
    fig, ax = plt.subplots(figsize=(9, 5))
    experiments = list(block_errors["experiment"].unique())
    blocks = list(BLOCKS.keys())
    x = np.arange(len(blocks))
    width = 0.35
    for idx, exp in enumerate(experiments):
        data = block_errors[block_errors["experiment"] == exp].set_index("block").loc[blocks]
        ax.bar(
            x + (idx - 0.5) * width,
            data["signed_pct_error"],
            width,
            label=exp,
            color="#4c78a8" if idx == 0 else "#f58518",
        )
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(blocks)
    ax.set_title("Error by Tensor Block")
    ax.set_ylabel("Signed total error (%)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "figure_3_error_by_tensor_block.png", dpi=180)
    plt.close(fig)


def plot_error_by_hour(hourly_errors, output_dir):
    fig, ax = plt.subplots(figsize=(10, 5))
    for exp, color in zip(hourly_errors["experiment"].unique(), ["#4c78a8", "#f58518"]):
        data = hourly_errors[hourly_errors["experiment"] == exp].sort_values("hour")
        ax.plot(data["hour"], data["signed_pct_error"], marker="o", lw=2, label=exp, color=color)
    ax.axhline(0, color="black", lw=1)
    ax.set_title("Error by Hour")
    ax.set_xlabel("Pickup hour of day")
    ax.set_ylabel("Signed total error (%)")
    ax.set_xticks(np.arange(N_HOURS))
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "figure_4_error_by_hour.png", dpi=180)
    plt.close(fig)


def plot_pred_vs_actual_hourly(results, output_dir):
    fig, axes = plt.subplots(len(results), 1, figsize=(11, 7), sharex=True)
    if len(results) == 1:
        axes = [axes]
    for ax, result in zip(axes, results):
        predicted = result.predicted.sum(axis=(0, 1))
        actual = result.actual.sum(axis=(0, 1))
        ax.plot(np.arange(N_HOURS), predicted, marker="o", lw=2, label="Predicted", color="#4c78a8")
        ax.plot(np.arange(N_HOURS), actual, marker="o", lw=2, label="Actual", color="#f58518")
        ax.set_title(f"{result.target_month}: Predicted vs Actual Hourly Trip Counts")
        ax.set_ylabel("Trips")
        ax.grid(True, alpha=0.25)
        ax.legend()
    axes[-1].set_xlabel("Pickup hour of day")
    axes[-1].set_xticks(np.arange(N_HOURS))
    fig.tight_layout()
    fig.savefig(output_dir / "figure_5_predicted_vs_actual_hourly_counts.png", dpi=180)
    plt.close(fig)


def plot_feb_counterfactual(counterfactual_result, output_dir):
    if counterfactual_result is None:
        return
    predicted = counterfactual_result.predicted
    observed = counterfactual_result.actual
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(["Predicted\nwithout pricing", "Observed\nwith pricing"], [predicted.sum(), observed.sum()], color=["#4c78a8", "#f58518"])
    ax.set_title("February Counterfactual Total Trips")
    ax.set_ylabel("Trips")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "figure_6_february_counterfactual_total_trips.png", dpi=180)
    plt.close(fig)


def write_validation_summary(metrics, block_errors, hourly_errors, validation, output_dir):
    lines = [
        "Model validation summary",
        "",
        "Backtest metrics:",
        metrics.to_string(index=False),
        "",
        "Validation checks:",
        validation.to_string(index=False),
        "",
    ]
    if validation["passed"].all():
        lines.append("Decision: validation passed; February counterfactual was run.")
    else:
        lines.append("Decision: validation failed; February counterfactual was skipped unless --force-counterfactual was used.")
    lines.extend(
        [
            "",
            "Interpretation:",
            "  Relative error is Frobenius norm ||predicted - actual|| / ||actual|| over the full tensor.",
            "  MAE and RMSE are computed over all pickup-dropoff-hour entries.",
            "  Block and hourly errors compare aggregate predicted and actual trip totals.",
        ]
    )
    text = "\n".join(lines) + "\n"
    (output_dir / "validation_summary.txt").write_text(text, encoding="utf-8")
    return text


def write_counterfactual_summary(result, block_df, hourly_df, endpoint_df, output_dir):
    if result is None:
        return "February counterfactual was not run because validation did not pass.\n"
    predicted = float(result.predicted.sum())
    observed = float(result.actual.sum())
    impact = predicted - observed
    block_rank = block_df.assign(abs_impact=block_df["estimated_impact_pred_minus_obs"].abs()).sort_values("abs_impact", ascending=False)
    hour_rank = hourly_df.assign(abs_impact=hourly_df["estimated_impact_pred_minus_obs"].abs()).sort_values("abs_impact", ascending=False).head(5)
    zone_rank = endpoint_df.assign(abs_impact=endpoint_df["combined_endpoint_impact"].abs()).sort_values("abs_impact", ascending=False).head(10)

    lines = [
        "February 2025 counterfactual summary",
        "",
        f"Predicted February without congestion pricing: {predicted:,.0f}",
        f"Observed February with congestion pricing: {observed:,.0f}",
        f"Estimated impact = predicted - observed: {impact:,.0f}",
        f"Estimated percent reduction: {safe_pct(impact, predicted):.2f}%",
        "",
        "Blocks with largest absolute impact:",
    ]
    for row in block_rank.itertuples(index=False):
        direction = "reduction" if row.estimated_impact_pred_minus_obs >= 0 else "observed above counterfactual"
        lines.append(
            f"  {row.block} ({row.block_label}): {row.estimated_impact_pred_minus_obs:,.0f} ({direction})"
        )
    lines.append("")
    lines.append("Hours with largest absolute impact:")
    for row in hour_rank.itertuples(index=False):
        direction = "reduction" if row.estimated_impact_pred_minus_obs >= 0 else "observed above counterfactual"
        lines.append(f"  Hour {int(row.hour):02d}: {row.estimated_impact_pred_minus_obs:,.0f} ({direction})")
    lines.append("")
    lines.append("Locations with largest absolute combined pickup/dropoff impact:")
    for row in zone_rank.itertuples(index=False):
        direction = "reduction" if row.combined_endpoint_impact >= 0 else "observed above counterfactual"
        lines.append(
            f"  LocationID {int(row.LocationID)} ({row.zone_name}): {row.combined_endpoint_impact:,.0f} ({direction})"
        )
    text = "\n".join(lines) + "\n"
    (output_dir / "february_counterfactual_summary.txt").write_text(text, encoding="utf-8")
    return text


def main():
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    require_parquet_engine()
    paths = resolve_parquet_paths(args.data_dir)
    lookup = load_zone_lookup(args.zone_lookup, output_dir)
    names = zone_name_map(lookup)

    tensors = {}
    for month in MONTH_FILES:
        print(f"Loading {month}: {paths[month]}")
        tensors[month] = build_monthly_tensor(month, paths[month])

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

    metrics = pd.DataFrame(
        [
            metric_row(r.name, r.target_month, r.predicted, r.actual)
            for r in backtests
        ]
    )
    block_errors = pd.DataFrame(
        [
            row
            for r in backtests
            for row in block_error_rows(r.name, r.target_month, r.predicted, r.actual)
        ]
    )
    hourly_errors = pd.DataFrame(
        [
            row
            for r in backtests
            for row in hourly_error_rows(r.name, r.target_month, r.predicted, r.actual)
        ]
    )
    validation = validation_passed(metrics, block_errors, hourly_errors, args)

    metrics.to_csv(output_dir / "backtest_metrics.csv", index=False)
    block_errors.to_csv(output_dir / "backtest_block_errors.csv", index=False)
    hourly_errors.to_csv(output_dir / "backtest_hourly_errors.csv", index=False)
    validation.to_csv(output_dir / "validation_checks.csv", index=False)

    run_counterfactual = bool(validation["passed"].all()) or args.force_counterfactual
    feb_result = None
    feb_block = feb_hourly = feb_pickup = feb_dropoff = feb_endpoint = None
    if run_counterfactual:
        feb_result = fit_and_predict(
            "february_counterfactual",
            ["2024-09", "2024-10", "2024-11", "2024-12"],
            "2025-02",
            tensors,
            args,
        )
        feb_block, feb_hourly, feb_pickup, feb_dropoff, feb_endpoint = counterfactual_tables(
            feb_result, names, output_dir
        )

    loss_results = backtests + ([feb_result] if feb_result is not None else [])
    save_training_loss_history(loss_results, output_dir)
    plot_training_loss(loss_results, output_dir)
    plot_pred_vs_actual_totals(metrics, output_dir)
    plot_error_by_block(block_errors, output_dir)
    plot_error_by_hour(hourly_errors, output_dir)
    plot_pred_vs_actual_hourly(backtests, output_dir)
    plot_feb_counterfactual(feb_result, output_dir)
    optimization_dir = write_optimization_report(loss_results, output_dir, args)

    validation_text = write_validation_summary(
        metrics, block_errors, hourly_errors, validation, output_dir
    )
    counterfactual_text = write_counterfactual_summary(
        feb_result, feb_block, feb_hourly, feb_endpoint, output_dir
    )

    print("")
    print(validation_text)
    print(counterfactual_text)
    print(f"Saved outputs to: {output_dir}")
    print(f"Saved optimization analysis to: {optimization_dir}")


if __name__ == "__main__":
    main()
