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
    Train nonnegative CP models on the December 2024 pre-policy baseline slice.
    Predict February 2025 without congestion pricing by applying the learned
    December hourly baseline pattern to the February prediction window.

Run one rank at a time:
    python scripts/nyc_congestion_pricing_continuous_time_tensor_completion.py \
      --data-dir ~/Downloads \
      --rank 12 \
      --output-dir outputs/continuous_time_rank12_only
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
TRAINING_PERIOD = "December 2024"
PREDICTION_PERIOD = "February 2025"
DECEMBER_TIME = np.arange(0, 744, dtype=np.int64)
FEBRUARY_TIME = np.arange(1488, 2160, dtype=np.int64)
FEBRUARY_BASELINE_DECEMBER_TIME = np.arange(0, 672, dtype=np.int64)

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
class CPModel:
    pickup: np.ndarray
    dropoff: np.ndarray
    time_factor: np.ndarray
    rank: int
    iterations: int
    lambda_reg: float
    initial_objective: float
    final_objective: float
    objective_reduction_pct: float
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
    parser.add_argument("--lambda-reg", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = script_dir.parent / "outputs" / f"continuous_time_rank{args.rank}_only"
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


def build_training_tensor(december: SparseTensor) -> TrainingTensor:
    mask = np.isin(december.time_index, DECEMBER_TIME)
    values = december.values[mask].astype(np.float32)
    positive = values[values > 0]
    scale = float(np.percentile(positive, 99)) if positive.size else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return TrainingTensor(
        pickup=december.pickup[mask].astype(np.int64),
        dropoff=december.dropoff[mask].astype(np.int64),
        time_index=december.time_index[mask].astype(np.int64),
        values=(values / scale).astype(np.float32),
        shape=(N_ZONES, N_ZONES, len(DECEMBER_TIME)),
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


def normalize_cp(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def regularized_loss(
    train: TrainingTensor,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    lambda_reg: float,
) -> float:
    pred = sparse_prediction_values(train.pickup, train.dropoff, train.time_index, A, B, C)
    x = train.values.astype(np.float64)
    x_norm_sq = float(np.dot(x, x))
    cross = float(np.dot(x, pred))
    model_norm_sq = cp_squared_norm(A, B, C)
    data_loss = 0.5 * (x_norm_sq - 2.0 * cross + model_norm_sq)
    reg_loss = 0.5 * lambda_reg * float(np.sum(A * A) + np.sum(B * B) + np.sum(C * C))
    return data_loss + reg_loss


def mttkrp(train: TrainingTensor, A: np.ndarray, B: np.ndarray, C: np.ndarray, mode: int) -> np.ndarray:
    rank = A.shape[1]
    values = train.values.astype(np.float64)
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


def fit_nonnegative_cp(
    train: TrainingTensor,
    rank: int,
    iterations: int,
    lambda_reg: float,
    seed: int,
) -> CPModel:
    rng = np.random.default_rng(seed + rank)
    I, J, K = train.shape
    A = rng.random((I, rank), dtype=np.float32) + 0.05
    B = rng.random((J, rank), dtype=np.float32) + 0.05
    C = rng.random((K, rank), dtype=np.float32) + 0.05
    A, B, C = normalize_cp(A, B, C)

    eps = 1e-8
    outer_history = []
    inner_history = []
    factor_time_totals = {"pickup": 0.0, "dropoff": 0.0, "time": 0.0}
    factor_counts = {"pickup": 0, "dropoff": 0, "time": 0}

    training_start = time.perf_counter()
    objective_start = time.perf_counter()
    initial_objective = regularized_loss(train, A, B, C, lambda_reg)
    initial_objective_time = time.perf_counter() - objective_start
    outer_history.append(
        {
            "rank": rank,
            "iteration": 0,
            "objective": initial_objective,
            "normalized_objective": 1.0,
            "objective_reduction_pct": 0.0,
            "iteration_time_seconds": 0.0,
            "objective_compute_seconds": initial_objective_time,
        }
    )

    final_objective = initial_objective
    objective_time_total = initial_objective_time
    objective_count = 1
    normalization_time_total = 0.0

    for iteration in range(1, iterations + 1):
        outer_start = time.perf_counter()
        global_inner_offset = (iteration - 1) * 3

        update_start = time.perf_counter()
        numerator = mttkrp(train, A, B, C, mode=0)
        denominator = A @ ((B.T @ B) * (C.T @ C)) + lambda_reg * A + eps
        A *= numerator / denominator
        elapsed = time.perf_counter() - update_start
        factor_time_totals["pickup"] += elapsed
        factor_counts["pickup"] += 1
        objective_start = time.perf_counter()
        inner_objective = regularized_loss(train, A, B, C, lambda_reg)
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
                "objective": inner_objective,
                "normalized_objective": inner_objective / initial_objective,
                "objective_reduction_pct": safe_pct(
                    initial_objective - inner_objective, initial_objective
                ),
                "update_time_seconds": elapsed,
                "objective_compute_seconds": objective_elapsed,
            }
        )

        update_start = time.perf_counter()
        numerator = mttkrp(train, A, B, C, mode=1)
        denominator = B @ ((A.T @ A) * (C.T @ C)) + lambda_reg * B + eps
        B *= numerator / denominator
        elapsed = time.perf_counter() - update_start
        factor_time_totals["dropoff"] += elapsed
        factor_counts["dropoff"] += 1
        objective_start = time.perf_counter()
        inner_objective = regularized_loss(train, A, B, C, lambda_reg)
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
                "objective": inner_objective,
                "normalized_objective": inner_objective / initial_objective,
                "objective_reduction_pct": safe_pct(
                    initial_objective - inner_objective, initial_objective
                ),
                "update_time_seconds": elapsed,
                "objective_compute_seconds": objective_elapsed,
            }
        )

        update_start = time.perf_counter()
        numerator = mttkrp(train, A, B, C, mode=2)
        denominator = C @ ((A.T @ A) * (B.T @ B)) + lambda_reg * C + eps
        C *= numerator / denominator
        elapsed = time.perf_counter() - update_start
        factor_time_totals["time"] += elapsed
        factor_counts["time"] += 1

        normalize_start = time.perf_counter()
        A, B, C = normalize_cp(A, B, C)
        normalization_time_total += time.perf_counter() - normalize_start

        objective_start = time.perf_counter()
        final_objective = regularized_loss(train, A, B, C, lambda_reg)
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
                "objective": final_objective,
                "normalized_objective": final_objective / initial_objective,
                "objective_reduction_pct": safe_pct(
                    initial_objective - final_objective, initial_objective
                ),
                "update_time_seconds": elapsed,
                "objective_compute_seconds": objective_elapsed,
            }
        )
        outer_elapsed = time.perf_counter() - outer_start
        outer_history.append(
            {
                "rank": rank,
                "iteration": iteration,
                "objective": final_objective,
                "normalized_objective": final_objective / initial_objective,
                "objective_reduction_pct": safe_pct(
                    initial_objective - final_objective, initial_objective
                ),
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
        lambda_reg=lambda_reg,
        initial_objective=initial_objective,
        final_objective=final_objective,
        objective_reduction_pct=safe_pct(initial_objective - final_objective, initial_objective),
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
    fig.savefig(output_dir / f"outer_loop_loss_rank{model.rank}.png", dpi=200)
    plt.close(fig)


def plot_inner_loss(model: CPModel, output_dir: Path) -> None:
    df = pd.DataFrame(model.inner_history)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["global_inner_step"], df["objective"], linewidth=1.8)
    ax.set_title(f"Inner-loop objective decrease, rank {model.rank}")
    ax.set_xlabel("Cumulative factor-update step")
    ax.set_ylabel("Objective after outer-loop")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"inner_loop_loss_rank{model.rank}.png", dpi=200)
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
        "  Training period: December 2024 pre-policy baseline.",
        "  Prediction period: February 2025.",
        "  February counterfactual uses the first 672 learned December hourly factors as the no-pricing baseline.",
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
        seed=args.seed,
    )
    predicted_total = zone_time_prediction_total(
        model, FEBRUARY_BASELINE_DECEMBER_TIME, train.value_scale
    )
    observed_total = february.total_trips
    difference = predicted_total - observed_total
    row = {
        "CP rank": rank,
        "Tensor shape": str(TENSOR_SHAPE),
        "Time dimension": N_TIME,
        "Training period": TRAINING_PERIOD,
        "Prediction period": PREDICTION_PERIOD,
        "Outer-loop iterations": args.iterations,
        "Inner-loop factor updates": model.runtime["inner_loop_factor_updates"],
        "Initial objective": model.initial_objective,
        "Final objective": model.final_objective,
        "Objective reduction %": model.objective_reduction_pct,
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
        predicted = block_predicted_total(
            model, FEBRUARY_BASELINE_DECEMBER_TIME, train.value_scale, block_name
        )
        observed = actual_block_total(february, block_name)
        block_rows.append(
            {
                "CP rank": rank,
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
    train = build_training_tensor(tensors["2024-12"])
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
            "CP rank",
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
            "CP rank",
            "Tensor shape",
            "Time dimension",
            "Outer-loop iterations",
            "Inner-loop factor updates",
            "Initial objective",
            "Final objective",
            "Objective reduction %",
            "Full script runtime",
            "Data loading time",
            "Tensor construction time",
            "Model optimization time",
            "Plot/export time",
            "Total outer-loop runtime",
            "Average outer-loop runtime",
            "Total inner-loop runtime",
            "Average inner-loop runtime",
            "Predicted February 2025 without congestion pricing",
            "Observed February 2025 with congestion pricing",
            "Difference = Predicted - Observed",
            "Percent difference",
        ]
    ].copy()
    print(concise.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))


if __name__ == "__main__":
    main()
