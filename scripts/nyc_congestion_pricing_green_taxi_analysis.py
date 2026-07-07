#!/usr/bin/env python3
"""
Green taxi continuous-time tensor completion and yellow-vs-green comparison.

This script reuses the yellow taxi tensor completion implementation for the
same final tensor design:

    pickup TLC LocationID x dropoff TLC LocationID x continuous chronological hour
    265 x 265 x 2160, 2024-12-01 00:00 through 2025-02-28 23:00

Green taxi source columns are verified from the parquet schema and then mapped
to the same LocationID/time-index system used by the yellow taxi experiments.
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


GREEN_MONTH_FILES = {
    "2024-12": "green_tripdata_2024-12.parquet",
    "2025-01": "green_tripdata_2025-01.parquet",
    "2025-02": "green_tripdata_2025-02.parquet",
}

GREEN_REQUIRED_COLUMNS = [
    "lpep_pickup_datetime",
    "lpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
]

PICKUP_COLUMN = "lpep_pickup_datetime"
SCALE_TARGET = 1e8
SCALE_EPS = 1e-8


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    repo_dir = script_dir.parent
    parser = argparse.ArgumentParser(
        description="Run green taxi tensor completion and compare against yellow taxi outputs."
    )
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "Downloads")
    parser.add_argument(
        "--tensor-output-dir",
        type=Path,
        default=repo_dir / "outputs" / "green_taxi_continuous_time_tensor",
    )
    parser.add_argument(
        "--baseline-output-dir",
        type=Path,
        default=repo_dir / "outputs" / "green_taxi_rank12_baseline",
    )
    parser.add_argument(
        "--regularized-output-dir",
        type=Path,
        default=repo_dir / "outputs" / "green_taxi_rank12_spatial_temporal_reweighted",
    )
    parser.add_argument(
        "--comparison-output-dir",
        type=Path,
        default=repo_dir / "outputs" / "yellow_vs_green_comparison",
    )
    parser.add_argument(
        "--yellow-baseline-dir",
        type=Path,
        default=repo_dir / "outputs" / "continuous_time_rank12_only",
    )
    parser.add_argument(
        "--yellow-regularized-dir",
        type=Path,
        default=repo_dir / "outputs" / "continuous_time_rank12_spatial_temporal_reweighted",
    )
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--lambda-reg", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.0)
    parser.add_argument("--temporal-lag-order", type=int, default=3)
    parser.add_argument("--differencing-lag", type=int, default=24)
    parser.add_argument("--temporal-ridge", type=float, default=1e-3)
    parser.add_argument("--alpha-rec", type=float, default=1.0)
    parser.add_argument("--alpha-spatial", type=float, default=1.0)
    parser.add_argument("--alpha-temporal", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=456)
    return parser.parse_args()


def resolve_green_parquet_paths(data_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    missing: list[str] = []
    search_dirs = ct.candidate_data_dirs(data_dir)
    for month, filename in GREEN_MONTH_FILES.items():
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
            "Missing green taxi parquet files:\n"
            + "\n".join(f"  - {item}" for item in missing)
            + "\nSearched:\n"
            + "\n".join(f"  - {path}" for path in search_dirs)
        )
    return paths


def verify_green_schema(paths: dict[str, Path], output_dir: Path) -> pd.DataFrame:
    rows = []
    for month, path in paths.items():
        schema = pd.read_parquet(path).head(0).dtypes
        missing = [column for column in GREEN_REQUIRED_COLUMNS if column not in schema.index]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
        for column, dtype in schema.items():
            rows.append(
                {
                    "month": month,
                    "file": path.name,
                    "column": column,
                    "dtype": str(dtype),
                    "required_for_tensor": column in GREEN_REQUIRED_COLUMNS,
                }
            )
    schema_df = pd.DataFrame(rows)
    schema_df.to_csv(output_dir / "green_taxi_schema.csv", index=False)
    return schema_df


def load_green_month(path: Path) -> tuple[pd.DataFrame, int]:
    df = pd.read_parquet(path, columns=GREEN_REQUIRED_COLUMNS)
    return df, len(df)


def construct_green_month_sparse(month: str, df: pd.DataFrame, raw_rows: int) -> ct.SparseTensor:
    clean = df.copy()
    clean["pickup_datetime"] = pd.to_datetime(clean[PICKUP_COLUMN], errors="coerce")
    clean["PULocationID"] = pd.to_numeric(clean["PULocationID"], errors="coerce")
    clean["DOLocationID"] = pd.to_numeric(clean["DOLocationID"], errors="coerce")
    clean = clean.dropna(subset=["pickup_datetime", "PULocationID", "DOLocationID"])
    start = ct.MONTH_STARTS[month]
    end = start + pd.Timedelta(hours=ct.MONTH_HOURS[month])
    clean = clean[
        (clean["pickup_datetime"] >= start) & (clean["pickup_datetime"] < end)
    ].copy()
    clean["PULocationID"] = clean["PULocationID"].astype(int)
    clean["DOLocationID"] = clean["DOLocationID"].astype(int)
    clean = clean[
        clean["PULocationID"].between(1, ct.N_ZONES)
        & clean["DOLocationID"].between(1, ct.N_ZONES)
    ].copy()
    clean["time_index"] = (
        (clean["pickup_datetime"] - ct.TENSOR_START).dt.total_seconds() // 3600
    ).astype(np.int64)
    clean = clean[clean["time_index"].between(0, ct.N_TIME - 1)].copy()

    grouped = (
        clean.groupby(["PULocationID", "DOLocationID", "time_index"], observed=True)
        .size()
        .reset_index(name="trip_count")
    )
    return ct.SparseTensor(
        pickup=grouped["PULocationID"].to_numpy(np.int64) - 1,
        dropoff=grouped["DOLocationID"].to_numpy(np.int64) - 1,
        time_index=grouped["time_index"].to_numpy(np.int64),
        values=grouped["trip_count"].to_numpy(np.float32),
        raw_rows=raw_rows,
        valid_rows=len(clean),
        dropped_rows=raw_rows - len(clean),
    )


def save_green_tensor_outputs(
    tensors: dict[str, ct.SparseTensor],
    continuous_tensor: ct.SparseTensor,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "green_taxi_tensor.npz",
        pickup=continuous_tensor.pickup.astype(np.int16),
        dropoff=continuous_tensor.dropoff.astype(np.int16),
        time_index=continuous_tensor.time_index.astype(np.int16),
        values=continuous_tensor.values.astype(np.float32),
        tensor_shape=np.asarray(ct.TENSOR_SHAPE, dtype=np.int64),
        start_time=str(ct.TENSOR_START),
        end_time_exclusive=str(ct.TENSOR_END_EXCLUSIVE),
        representation="sparse_od_hour_trip_counts",
    )
    monthly = pd.DataFrame(ct.monthly_summary_rows(tensors)).rename(
        columns={
            "total_trips": "green_total_trips",
            "nonzero_entries": "green_nonzero_entries",
        }
    )
    monthly.to_csv(output_dir / "green_taxi_monthly_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "taxi_type": "green",
                "tensor_shape": str(ct.TENSOR_SHAPE),
                "time_dimension": ct.N_TIME,
                "time_start": str(ct.TENSOR_START),
                "time_end_exclusive": str(ct.TENSOR_END_EXCLUSIVE),
                "nonzero_od_hour_entries": continuous_tensor.nnz,
                "total_trips": continuous_tensor.total_trips,
                "tensor_sparsity": 1.0
                - continuous_tensor.nnz / float(np.prod(ct.TENSOR_SHAPE)),
                "average_trips_per_nonzero_entry": continuous_tensor.total_trips
                / continuous_tensor.nnz
                if continuous_tensor.nnz
                else np.nan,
                "raw_rows": continuous_tensor.raw_rows,
                "valid_rows": continuous_tensor.valid_rows,
                "dropped_rows": continuous_tensor.dropped_rows,
            }
        ]
    ).to_csv(output_dir / "green_taxi_tensor_summary.csv", index=False)

    block_rows = []
    for month, tensor in tensors.items():
        masks = ct.block_masks(tensor)
        for block, info in ct.BLOCKS.items():
            block_rows.append(
                {
                    "month": month,
                    "block": block,
                    "block_label": info["label"],
                    "observed_trips": float(tensor.values[masks[block]].sum()),
                    "nonzero_entries": int(masks[block].sum()),
                }
            )
    pd.DataFrame(block_rows).to_csv(output_dir / "green_taxi_block_summary.csv", index=False)


def model_result_row(
    model: ct.CPModel,
    train: ct.TrainingTensor,
    february: ct.SparseTensor,
    model_name: str,
    args: argparse.Namespace,
) -> dict:
    predicted_total = ct.factor_total(
        model.pickup, model.dropoff, model.time_factor[ct.FEBRUARY_TIME], train.value_scale
    )
    observed_total = february.total_trips
    difference = predicted_total - observed_total
    return {
        "taxi_type": "green",
        "model": model_name,
        "rank": model.rank,
        "tensor_shape": str(ct.TENSOR_SHAPE),
        "time_dimension": ct.N_TIME,
        "outer_loop_iterations": args.iterations,
        "inner_loop_factor_updates": model.runtime["inner_loop_factor_updates"],
        "spatial_regularization_enabled": model.spatial_regularization_enabled,
        "temporal_regularization_enabled": model.temporal_regularization_enabled,
        "loss_scaling_reweighting_enabled": True,
        "initial_objective": model.initial_objective,
        "final_objective": model.final_objective,
        "objective_reduction_percent": model.objective_reduction_pct,
        "predicted_february_without_congestion_pricing": predicted_total,
        "observed_february_with_congestion_pricing": observed_total,
        "difference_predicted_minus_observed": difference,
        "percent_difference": ct.safe_pct(difference, observed_total),
        "initial_reconstruction_loss": model.initial_losses.raw_reconstruction,
        "final_reconstruction_loss": model.final_losses.raw_reconstruction,
        "initial_spatial_regularization_loss": model.initial_losses.raw_spatial,
        "final_spatial_regularization_loss": model.final_losses.raw_spatial,
        "initial_temporal_regularization_loss": model.initial_losses.raw_temporal,
        "final_temporal_regularization_loss": model.final_losses.raw_temporal,
    }


def plot_line(df: pd.DataFrame, x: str, y: str, title: str, ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df[x], df[y], linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_inner(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["global_inner_step"], df["objective"], linewidth=1.8)
    ax.set_title("Green Taxi Inner-loop Objective")
    ax.set_xlabel("Cumulative factor-update step")
    ax.set_ylabel("Objective after factor update")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_green_model(
    train: ct.TrainingTensor,
    february: ct.SparseTensor,
    args: argparse.Namespace,
    output_dir: Path,
    model_name: str,
    spatial: bool,
    temporal: bool,
) -> tuple[ct.CPModel, dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = ct.fit_nonnegative_cp(
        train=train,
        rank=args.rank,
        iterations=args.iterations,
        lambda_reg=args.lambda_reg,
        gamma=args.gamma,
        spatial_regularization_enabled=spatial,
        temporal_regularization_enabled=temporal,
        temporal_lag_order=args.temporal_lag_order,
        differencing_lag=args.differencing_lag,
        temporal_ridge=args.temporal_ridge,
        alpha_rec=args.alpha_rec,
        alpha_spatial=args.alpha_spatial,
        alpha_temporal=args.alpha_temporal,
        seed=args.seed + (1000 if spatial or temporal else 0),
    )
    # The tensor completion model is trained only on Dec-Jan observed entries.
    # Forecast the learned Dec-Jan time factors into February before computing
    # the counterfactual so unobserved February slices are not treated as zero.
    model.time_factor = ct.forecast_temporal_factor(
        model.time_factor,
        args.temporal_lag_order,
        args.differencing_lag,
        ct.FEBRUARY_START_INDEX,
        ct.N_TIME,
        args.temporal_ridge,
    )
    outer = pd.DataFrame(model.outer_history)
    inner = pd.DataFrame(model.inner_history)
    outer.to_csv(output_dir / f"green_outer_loop_trace_rank{args.rank}.csv", index=False)
    inner.to_csv(output_dir / f"green_inner_loop_trace_rank{args.rank}.csv", index=False)
    pd.DataFrame([model.runtime]).to_csv(
        output_dir / f"green_runtime_rank{args.rank}.csv", index=False
    )
    result = model_result_row(model, train, february, model_name, args)
    pd.DataFrame([result]).to_csv(output_dir / f"green_final_result_rank{args.rank}.csv", index=False)
    plot_line(
        outer[outer["iteration"] > 0],
        "iteration",
        "objective",
        f"Green Taxi Outer-loop Objective, rank {args.rank}",
        "Objective",
        output_dir / f"outer_loop_loss_rank{args.rank}.png",
    )
    plot_inner(inner, output_dir / f"inner_loop_loss_rank{args.rank}.png")
    return model, result


def scaled_series(values: pd.Series) -> pd.Series:
    initial = float(values.iloc[0])
    return SCALE_TARGET * values.astype(float) / (initial + SCALE_EPS)


def export_green_regularized_scaled_losses(model: ct.CPModel, output_dir: Path, rank: int) -> None:
    outer = pd.DataFrame(model.outer_history).copy()
    trace = pd.DataFrame(
        {
            "iteration": outer["iteration"],
            "raw_reconstruction_loss": outer["raw_reconstruction_loss"],
            "raw_spatial_regularization_loss": outer["raw_spatial_regularization"],
            "raw_temporal_regularization_loss": outer["raw_temporal_regularization"],
        }
    )
    trace["raw_total_loss"] = (
        trace["raw_reconstruction_loss"]
        + trace["raw_spatial_regularization_loss"]
        + trace["raw_temporal_regularization_loss"]
    )
    trace["scaled_reconstruction_loss"] = scaled_series(trace["raw_reconstruction_loss"])
    trace["scaled_spatial_regularization_loss"] = scaled_series(
        trace["raw_spatial_regularization_loss"]
    )
    trace["scaled_temporal_regularization_loss"] = scaled_series(
        trace["raw_temporal_regularization_loss"]
    )
    trace["scaled_total_loss"] = scaled_series(trace["raw_total_loss"])
    trace.to_csv(output_dir / f"green_regularized_loss_trace_rank{rank}.csv", index=False)

    plot_specs = [
        (
            "scaled_reconstruction_loss",
            "Scaled Green Tensor Completion Loss",
            f"green_reconstruction_loss_scaled_rank{rank}.png",
        ),
        (
            "scaled_spatial_regularization_loss",
            "Scaled Green Spatial Regularization Loss",
            f"green_spatial_regularization_loss_scaled_rank{rank}.png",
        ),
        (
            "scaled_temporal_regularization_loss",
            "Scaled Green Temporal Regularization Loss",
            f"green_temporal_regularization_loss_scaled_rank{rank}.png",
        ),
        (
            "scaled_total_loss",
            "Scaled Green Total Loss",
            f"green_total_loss_scaled_rank{rank}.png",
        ),
    ]
    for column, title, filename in plot_specs:
        plot_line(
            trace,
            "iteration",
            column,
            title,
            "Scaled loss / objective value",
            output_dir / filename,
        )


def read_result_value(row: pd.Series, candidates: list[str]) -> float:
    for candidate in candidates:
        if candidate in row.index:
            return float(row[candidate])
    return np.nan


def yellow_monthly_summary(yellow_regularized_dir: Path) -> pd.DataFrame:
    monthly_path = yellow_regularized_dir / "monthly_continuous_time_summary.csv"
    monthly = pd.read_csv(monthly_path)
    return monthly.rename(
        columns={
            "total_trips": "yellow_total_trips",
            "nonzero_entries": "yellow_nonzero_entries",
        }
    )


def result_from_existing_output(
    taxi_type: str,
    model_name: str,
    result_path: Path,
    monthly: pd.DataFrame,
    tensor_summary: dict,
) -> dict:
    result = pd.read_csv(result_path).iloc[0]
    dec = float(monthly.loc[monthly["month"] == "2024-12", f"{taxi_type}_total_trips"].iloc[0])
    jan = float(monthly.loc[monthly["month"] == "2025-01", f"{taxi_type}_total_trips"].iloc[0])
    feb = float(monthly.loc[monthly["month"] == "2025-02", f"{taxi_type}_total_trips"].iloc[0])
    predicted = read_result_value(
        result,
        [
            "predicted_february_without_congestion_pricing",
            "Predicted February 2025 without congestion pricing",
        ],
    )
    observed = read_result_value(
        result,
        [
            "observed_february_with_congestion_pricing",
            "Observed February 2025 with congestion pricing",
        ],
    )
    difference = read_result_value(
        result,
        ["difference_predicted_minus_observed", "Difference = Predicted - Observed"],
    )
    percent = read_result_value(result, ["percent_difference", "Percent difference"])
    return {
        "taxi_type": taxi_type,
        "model": model_name,
        "observed_december_trips": dec,
        "observed_january_trips": jan,
        "observed_february_trips": feb,
        "predicted_february_without_congestion_pricing": predicted,
        "observed_february_with_congestion_pricing": observed,
        "difference_predicted_minus_observed": difference,
        "percent_difference": percent,
        "tensor_sparsity": tensor_summary["tensor_sparsity"],
        "nonzero_od_hour_entries": tensor_summary["nonzero_od_hour_entries"],
        "average_trips_per_nonzero_entry": tensor_summary["average_trips_per_nonzero_entry"],
    }


def build_comparison_outputs(
    args: argparse.Namespace,
    green_monthly: pd.DataFrame,
    green_tensor_summary: pd.Series,
    comparison_dir: Path,
) -> None:
    comparison_dir.mkdir(parents=True, exist_ok=True)
    yellow_monthly = yellow_monthly_summary(args.yellow_regularized_dir)
    yellow_total = float(yellow_monthly["yellow_total_trips"].sum())
    yellow_nnz = int(yellow_monthly["yellow_nonzero_entries"].sum())
    yellow_tensor_summary = {
        "tensor_sparsity": 1.0 - yellow_nnz / float(np.prod(ct.TENSOR_SHAPE)),
        "nonzero_od_hour_entries": yellow_nnz,
        "average_trips_per_nonzero_entry": yellow_total / yellow_nnz if yellow_nnz else np.nan,
    }
    green_summary = {
        "tensor_sparsity": float(green_tensor_summary["tensor_sparsity"]),
        "nonzero_od_hour_entries": int(green_tensor_summary["nonzero_od_hour_entries"]),
        "average_trips_per_nonzero_entry": float(
            green_tensor_summary["average_trips_per_nonzero_entry"]
        ),
    }

    rows = [
        result_from_existing_output(
            "yellow",
            "baseline_rank12",
            args.yellow_baseline_dir / "final_result_rank12.csv",
            yellow_monthly,
            yellow_tensor_summary,
        ),
        result_from_existing_output(
            "green",
            "baseline_rank12",
            args.baseline_output_dir / f"green_final_result_rank{args.rank}.csv",
            green_monthly,
            green_summary,
        ),
    ]
    yellow_regularized_result = args.yellow_regularized_dir / "final_result_rank12.csv"
    green_regularized_result = (
        args.regularized_output_dir / f"green_final_result_rank{args.rank}.csv"
    )
    if yellow_regularized_result.exists() and green_regularized_result.exists():
        rows.extend(
            [
                result_from_existing_output(
                    "yellow",
                    "spatial_temporal_reweighted_rank12",
                    yellow_regularized_result,
                    yellow_monthly,
                    yellow_tensor_summary,
                ),
                result_from_existing_output(
                    "green",
                    "spatial_temporal_reweighted_rank12",
                    green_regularized_result,
                    green_monthly,
                    green_summary,
                ),
            ]
        )
    counterfactual = pd.DataFrame(rows)
    counterfactual.to_csv(
        comparison_dir / "yellow_vs_green_counterfactual_comparison.csv", index=False
    )

    monthly_rows = []
    for month in ["2024-12", "2025-01", "2025-02"]:
        monthly_rows.append(
            {
                "month": month,
                "taxi_type": "yellow",
                "observed_trips": float(
                    yellow_monthly.loc[
                        yellow_monthly["month"] == month, "yellow_total_trips"
                    ].iloc[0]
                ),
            }
        )
        monthly_rows.append(
            {
                "month": month,
                "taxi_type": "green",
                "observed_trips": float(
                    green_monthly.loc[
                        green_monthly["month"] == month, "green_total_trips"
                    ].iloc[0]
                ),
            }
        )
    monthly_totals = pd.DataFrame(monthly_rows)
    monthly_totals.to_csv(comparison_dir / "yellow_vs_green_monthly_totals.csv", index=False)

    sparsity = counterfactual[
        [
            "taxi_type",
            "model",
            "tensor_sparsity",
            "nonzero_od_hour_entries",
            "average_trips_per_nonzero_entry",
        ]
    ].drop_duplicates()
    sparsity.to_csv(comparison_dir / "yellow_vs_green_sparsity_summary.csv", index=False)

    write_comparison_summary(counterfactual, monthly_totals, sparsity, comparison_dir)
    plot_comparison_graphs(counterfactual, monthly_totals, comparison_dir)


def write_comparison_summary(
    counterfactual: pd.DataFrame,
    monthly_totals: pd.DataFrame,
    sparsity: pd.DataFrame,
    comparison_dir: Path,
) -> None:
    lines = [
        "Yellow vs green taxi continuous-time tensor comparison",
        "",
        "Monthly observed totals:",
        monthly_totals.to_string(index=False),
        "",
        "Counterfactual comparison:",
        counterfactual.to_string(index=False),
        "",
        "Sparsity summary:",
        sparsity.to_string(index=False),
    ]
    (comparison_dir / "yellow_vs_green_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def plot_comparison_graphs(
    counterfactual: pd.DataFrame, monthly_totals: pd.DataFrame, comparison_dir: Path
) -> None:
    pivot = monthly_totals.pivot(index="month", columns="taxi_type", values="observed_trips")
    fig, ax = plt.subplots(figsize=(8, 5))
    pivot[["yellow", "green"]].plot(kind="bar", ax=ax)
    ax.set_title("Yellow vs Green Monthly Observed Trips")
    ax.set_xlabel("Month")
    ax.set_ylabel("Observed trips")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(comparison_dir / "yellow_vs_green_monthly_totals.png", dpi=200)
    plt.close(fig)

    baseline = counterfactual[counterfactual["model"] == "baseline_rank12"].copy()
    labels = baseline["taxi_type"].str.title().to_numpy()
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        x - width / 2,
        baseline["predicted_february_without_congestion_pricing"],
        width,
        label="Predicted counterfactual",
    )
    ax.bar(
        x + width / 2,
        baseline["observed_february_with_congestion_pricing"],
        width,
        label="Observed February",
    )
    ax.set_title("Yellow vs Green February Predicted vs Observed")
    ax.set_xlabel("Taxi type")
    ax.set_ylabel("Trips")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(comparison_dir / "yellow_vs_green_predicted_vs_observed_february.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, baseline["percent_difference"])
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("Yellow vs Green February Percent Difference")
    ax.set_xlabel("Taxi type")
    ax.set_ylabel("Percent difference")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(comparison_dir / "yellow_vs_green_percent_difference.png", dpi=200)
    plt.close(fig)


def main() -> None:
    start = time.perf_counter()
    args = parse_args()
    for directory in [
        args.tensor_output_dir,
        args.baseline_output_dir,
        args.regularized_output_dir,
        args.comparison_output_dir,
    ]:
        directory.expanduser().resolve().mkdir(parents=True, exist_ok=True)

    paths = resolve_green_parquet_paths(args.data_dir)
    verify_green_schema(paths, args.tensor_output_dir)

    load_start = time.perf_counter()
    raw_months = {month: load_green_month(paths[month]) for month in GREEN_MONTH_FILES}
    data_loading_seconds = time.perf_counter() - load_start

    tensor_start = time.perf_counter()
    tensors = {
        month: construct_green_month_sparse(month, raw_months[month][0], raw_months[month][1])
        for month in ["2024-12", "2025-01", "2025-02"]
    }
    continuous_tensor = ct.concatenate_sparse(
        [tensors[month] for month in ["2024-12", "2025-01", "2025-02"]]
    )
    train = ct.build_training_tensor(
        ct.concatenate_sparse([tensors["2024-12"], tensors["2025-01"]])
    )
    february = tensors["2025-02"]
    tensor_construction_seconds = time.perf_counter() - tensor_start
    save_green_tensor_outputs(tensors, continuous_tensor, args.tensor_output_dir)

    baseline_model, baseline_result = run_green_model(
        train,
        february,
        args,
        args.baseline_output_dir,
        "baseline_rank12",
        spatial=False,
        temporal=False,
    )
    regularized_model, regularized_result = run_green_model(
        train,
        february,
        args,
        args.regularized_output_dir,
        "spatial_temporal_reweighted_rank12",
        spatial=True,
        temporal=True,
    )
    export_green_regularized_scaled_losses(
        regularized_model, args.regularized_output_dir, args.rank
    )

    green_monthly = pd.read_csv(args.tensor_output_dir / "green_taxi_monthly_summary.csv")
    green_tensor_summary = pd.read_csv(
        args.tensor_output_dir / "green_taxi_tensor_summary.csv"
    ).iloc[0]
    build_comparison_outputs(args, green_monthly, green_tensor_summary, args.comparison_output_dir)

    runtime = {
        "data_loading_seconds": data_loading_seconds,
        "tensor_construction_seconds": tensor_construction_seconds,
        "baseline_model_seconds": baseline_model.runtime["total_training_time_seconds"],
        "regularized_model_seconds": regularized_model.runtime["total_training_time_seconds"],
        "full_script_seconds": time.perf_counter() - start,
    }
    pd.DataFrame([runtime]).to_csv(
        args.comparison_output_dir / "green_taxi_pipeline_runtime.csv", index=False
    )

    summary = pd.DataFrame([baseline_result, regularized_result])
    print(summary.to_string(index=False, float_format=lambda value: f"{value:,.3f}"))


if __name__ == "__main__":
    main()
