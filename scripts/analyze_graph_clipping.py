#!/usr/bin/env python3
"""
Lightweight Phase 2 clipping diagnostics for graph-based NYC taxi forecasts.

This script only reads existing saved prediction outputs. It does not retrain
models, rerun benchmarks, or change the forecasting pipeline.
"""

from __future__ import annotations

import argparse
import os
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

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
N_ZONES = 265
FEBRUARY_HOURS = 28 * 24
TENSOR_SIZE = N_ZONES * N_ZONES * FEBRUARY_HOURS
EPS = 1e-9
REQUIRED_COLUMNS = ["tpep_pickup_datetime", "PULocationID", "DOLocationID"]


@dataclass(frozen=True)
class GraphPredictionOutput:
    model: str
    path: Path
    key: str


GRAPH_PREDICTION_OUTPUTS = [
    GraphPredictionOutput(
        model="aIII_coarse_to_fine",
        path=REPO_DIR
        / "outputs"
        / "continuous_time_rank12_coarse_to_fine_AIII"
        / "disaggregated_hourly_counterfactual_february.npz",
        key="hourly_prediction",
    ),
    GraphPredictionOutput(
        model="aIII_debug_corrected",
        path=REPO_DIR
        / "outputs"
        / "continuous_time_rank12_coarse_to_fine_AIII_debug_corrected"
        / "disaggregated_hourly_counterfactual_february.npz",
        key="hourly_prediction",
    ),
    GraphPredictionOutput(
        model="aIII_full_training",
        path=REPO_DIR
        / "outputs"
        / "continuous_time_rank12_coarse_to_fine_AIII_full_training"
        / "disaggregated_hourly_counterfactual_february.npz",
        key="hourly_prediction",
    ),
]

GRAPH_MODEL_OUTPUTS_WITHOUT_PREDICTIONS = [
    "outputs/continuous_time_rank12_spatial_temporal_regularized",
    "outputs/continuous_time_rank12_spatial_temporal_reweighted",
    "outputs/green_taxi_rank12_spatial_temporal_reweighted",
]

ALPHA_OUTPUT_GLOBS = [
    "outputs/**/alpha*_clipping_analysis.csv",
    "outputs/**/alpha*_metrics.csv",
    "outputs/**/graph_alpha*.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze clipping effects in existing graph forecast prediction outputs."
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "improvement_phase2",
    )
    return parser.parse_args()


def candidate_data_dirs(data_dir: Path | None) -> list[Path]:
    candidates = []
    if data_dir is not None:
        candidates.append(data_dir.expanduser())
    candidates.extend([Path.cwd(), SCRIPT_DIR, Path.home() / "Downloads"])
    result = []
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            result.append(resolved)
    return result


def resolve_february_parquet(data_dir: Path | None) -> Path:
    filename = "yellow_tripdata_2025-02.parquet"
    for directory in candidate_data_dirs(data_dir):
        path = directory / filename
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Missing {filename}. Provide --data-dir with the TLC February parquet file."
    )


def load_actual_february(parquet_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_parquet(parquet_path, columns=REQUIRED_COLUMNS)
    clean = df.copy()
    clean["pickup_datetime"] = pd.to_datetime(clean["tpep_pickup_datetime"], errors="coerce")
    clean["PULocationID"] = pd.to_numeric(clean["PULocationID"], errors="coerce")
    clean["DOLocationID"] = pd.to_numeric(clean["DOLocationID"], errors="coerce")
    clean = clean.dropna(subset=["pickup_datetime", "PULocationID", "DOLocationID"])
    start = pd.Timestamp("2025-02-01 00:00:00")
    end = pd.Timestamp("2025-03-01 00:00:00")
    clean = clean[(clean["pickup_datetime"] >= start) & (clean["pickup_datetime"] < end)].copy()
    clean["PULocationID"] = clean["PULocationID"].astype(int)
    clean["DOLocationID"] = clean["DOLocationID"].astype(int)
    clean = clean[
        clean["PULocationID"].between(1, N_ZONES)
        & clean["DOLocationID"].between(1, N_ZONES)
    ].copy()
    clean["time_index"] = (
        (clean["pickup_datetime"] - start).dt.total_seconds() // 3600
    ).astype(np.int64)
    grouped = (
        clean.groupby(["PULocationID", "DOLocationID", "time_index"], observed=True)
        .size()
        .reset_index(name="trip_count")
    )
    return (
        grouped["PULocationID"].to_numpy(np.int64) - 1,
        grouped["DOLocationID"].to_numpy(np.int64) - 1,
        grouped["time_index"].to_numpy(np.int64),
        grouped["trip_count"].to_numpy(np.float64),
    )


def actual_aggregates(
    pickup: np.ndarray, dropoff: np.ndarray, time_index: np.ndarray, values: np.ndarray
) -> dict[str, np.ndarray]:
    return {
        "daily": np.bincount(time_index // 24, weights=values, minlength=28),
        "pickup": np.bincount(pickup, weights=values, minlength=N_ZONES),
        "dropoff": np.bincount(dropoff, weights=values, minlength=N_ZONES),
        "od": np.bincount(
            pickup * N_ZONES + dropoff,
            weights=values,
            minlength=N_ZONES * N_ZONES,
        ).reshape(N_ZONES, N_ZONES),
    }


def prediction_aggregates(prediction: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "daily": prediction.sum(axis=(0, 1)).reshape(28, 24).sum(axis=1),
        "pickup": prediction.sum(axis=(1, 2)),
        "dropoff": prediction.sum(axis=(0, 2)),
        "od": prediction.sum(axis=2),
    }


def wape(predicted: np.ndarray, actual: np.ndarray) -> float:
    denom = float(actual.sum())
    return 100.0 * float(np.abs(predicted - actual).sum()) / denom if denom else np.nan


def poisson_deviance(
    prediction: np.ndarray,
    pickup: np.ndarray,
    dropoff: np.ndarray,
    time_index: np.ndarray,
    values: np.ndarray,
) -> float:
    mu_at_actual = np.maximum(prediction[pickup, dropoff, time_index].astype(np.float64), EPS)
    y = values.astype(np.float64)
    total_deviance = 2.0 * (
        float(np.sum(y * np.log(y / mu_at_actual))) - float(y.sum()) + float(prediction.sum())
    )
    return total_deviance / TENSOR_SIZE


def metrics(
    prediction: np.ndarray,
    actual: dict[str, np.ndarray],
    sparse_actual: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, float]:
    pred = prediction_aggregates(prediction)
    pickup, dropoff, time_index, values = sparse_actual
    return {
        "daily_wape": wape(pred["daily"], actual["daily"]),
        "pickup_wape": wape(pred["pickup"], actual["pickup"]),
        "dropoff_wape": wape(pred["dropoff"], actual["dropoff"]),
        "od_wape": wape(pred["od"], actual["od"]),
        "poisson_deviance": poisson_deviance(prediction, pickup, dropoff, time_index, values),
    }


def analyze_output(
    output: GraphPredictionOutput,
    actual: dict[str, np.ndarray],
    sparse_actual: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> dict:
    data = np.load(output.path, allow_pickle=False)
    prediction_before = data[output.key].astype(np.float64, copy=False)
    if prediction_before.shape != (N_ZONES, N_ZONES, FEBRUARY_HOURS):
        raise ValueError(
            f"{output.path}:{output.key} has shape {prediction_before.shape}; "
            f"expected {(N_ZONES, N_ZONES, FEBRUARY_HOURS)}"
        )
    prediction_after = np.maximum(prediction_before, 0.0)

    before_metrics = metrics(prediction_before, actual, sparse_actual)
    after_metrics = metrics(prediction_after, actual, sparse_actual)
    negative_count = int(np.sum(prediction_before < 0))
    zero_count_after = int(np.sum(prediction_after == 0))
    total_before = float(prediction_before.sum())
    total_after = float(prediction_after.sum())
    return {
        "model": output.model,
        "prediction_source": str(output.path),
        "prediction_key": output.key,
        "prediction_cells": int(prediction_before.size),
        "negative_count_before_clipping": negative_count,
        "negative_fraction_before_clipping": negative_count / float(prediction_before.size),
        "negative_percentage_before_clipping": 100.0 * negative_count / float(prediction_before.size),
        "minimum_prediction_before_clipping": float(prediction_before.min()),
        "maximum_prediction_before_clipping": float(prediction_before.max()),
        "total_predicted_demand_before_clipping": total_before,
        "zero_count_after_clipping": zero_count_after,
        "zero_fraction_after_clipping": zero_count_after / float(prediction_after.size),
        "total_predicted_demand_after_clipping": total_after,
        "total_predicted_demand_change_after_clipping": total_after - total_before,
        "daily_wape_before_clipping": before_metrics["daily_wape"],
        "pickup_wape_before_clipping": before_metrics["pickup_wape"],
        "dropoff_wape_before_clipping": before_metrics["dropoff_wape"],
        "od_wape_before_clipping": before_metrics["od_wape"],
        "poisson_deviance_before_clipping": before_metrics["poisson_deviance"],
        "daily_wape_after_clipping": after_metrics["daily_wape"],
        "pickup_wape_after_clipping": after_metrics["pickup_wape"],
        "dropoff_wape_after_clipping": after_metrics["dropoff_wape"],
        "od_wape_after_clipping": after_metrics["od_wape"],
        "poisson_deviance_after_clipping": after_metrics["poisson_deviance"],
    }


def plot_negative_fraction(analysis: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if analysis.empty:
        ax.text(0.5, 0.5, "No saved graph prediction arrays found", ha="center", va="center")
    else:
        ax.bar(
            analysis["model"],
            analysis["negative_percentage_before_clipping"],
            color="#4c78a8",
        )
        ax.tick_params(axis="x", rotation=25)
    ax.set_ylabel("Negative predictions before clipping (%)")
    ax.set_title("Negative Prediction Fraction")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "negative_prediction_fraction.png", dpi=180)
    plt.close(fig)


def markdown_table(data: pd.DataFrame, columns: list[str], float_digits: int = 6) -> str:
    if data.empty:
        return "_No rows available._"
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for _, row in data[columns].iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:.{float_digits}f}")
            else:
                cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator, *rows])


def find_alpha_experiment_files() -> list[Path]:
    files: list[Path] = []
    for pattern in ALPHA_OUTPUT_GLOBS:
        files.extend(REPO_DIR.glob(pattern))
    return sorted(path for path in set(files) if path.is_file())


def write_summary(analysis: pd.DataFrame, output_dir: Path, actual_path: Path) -> None:
    alpha_files = find_alpha_experiment_files()
    summary_cols = [
        "model",
        "negative_count_before_clipping",
        "negative_percentage_before_clipping",
        "minimum_prediction_before_clipping",
        "maximum_prediction_before_clipping",
        "total_predicted_demand_before_clipping",
        "total_predicted_demand_after_clipping",
        "total_predicted_demand_change_after_clipping",
    ]
    metric_cols = [
        "model",
        "daily_wape_before_clipping",
        "daily_wape_after_clipping",
        "pickup_wape_before_clipping",
        "pickup_wape_after_clipping",
        "dropoff_wape_before_clipping",
        "dropoff_wape_after_clipping",
        "od_wape_before_clipping",
        "od_wape_after_clipping",
        "poisson_deviance_before_clipping",
        "poisson_deviance_after_clipping",
    ]

    md_lines = [
        "# NYC Taxi Forecasting Improvement Plan - Phase 2 Clipping Diagnostic",
        "",
        "## Scope",
        "",
        "- Lightweight diagnostic only.",
        "- No models were retrained.",
        "- The full benchmark was not rerun.",
        "- The forecasting pipeline was not changed.",
        "",
        f"Actuals used for metric calculation: `{actual_path}`",
        "",
        "## Existing Prediction Outputs Analyzed",
        "",
    ]
    if analysis.empty:
        md_lines.append("_No saved graph prediction arrays were found._")
    else:
        for row in analysis.itertuples(index=False):
            md_lines.append(f"- `{row.model}`: `{row.prediction_source}` key `{row.prediction_key}`")

    md_lines.extend(
        [
            "",
            "## Graph Outputs Without Saved Cell-Level Predictions",
            "",
        ]
    )
    for item in GRAPH_MODEL_OUTPUTS_WITHOUT_PREDICTIONS:
        md_lines.append(f"- `{item}`")

    md_lines.extend(["", "## Raw Prediction Diagnostics", ""])
    md_lines.append(markdown_table(analysis, summary_cols))
    md_lines.extend(["", "## Before vs After Clipping Metrics", ""])
    md_lines.append(markdown_table(analysis, metric_cols))

    md_lines.extend(["", "## Graph Regularization Strength", ""])
    if alpha_files:
        md_lines.append("Existing alpha experiment CSVs were found, but this script does not infer a common schema across them:")
        for path in alpha_files:
            md_lines.append(f"- `{path}`")
        md_lines.append("")
        md_lines.append("No alpha sweep figures were generated because no saved alpha-specific prediction arrays with a consistent metric schema were available.")
    else:
        md_lines.append("No existing alpha sweep artifacts were found. `negative_prediction_fraction_vs_alpha.png` and `forecast_metrics_vs_alpha.png` were not generated.")

    if analysis.empty:
        conclusion = [
            "The current artifacts do not contain saved graph prediction arrays, so clipping effects cannot be evaluated without regenerating predictions.",
        ]
    else:
        max_negative = int(analysis["negative_count_before_clipping"].max())
        max_change = float(analysis["total_predicted_demand_change_after_clipping"].abs().max())
        metric_pairs = [
            ("daily_wape_before_clipping", "daily_wape_after_clipping"),
            ("pickup_wape_before_clipping", "pickup_wape_after_clipping"),
            ("dropoff_wape_before_clipping", "dropoff_wape_after_clipping"),
            ("od_wape_before_clipping", "od_wape_after_clipping"),
            ("poisson_deviance_before_clipping", "poisson_deviance_after_clipping"),
        ]
        max_metric_change = max(
            float((analysis[after] - analysis[before]).abs().max())
            for before, after in metric_pairs
        )
        if max_negative == 0 and max_change == 0.0 and max_metric_change == 0.0:
            conclusion = [
                "For the cached graph prediction arrays available in this repository, clipping is a no-op.",
                "Negative prediction count is zero, total predicted demand is unchanged, and before/after metrics are identical.",
                "Therefore, the current performance improvement visible in these cached graph outputs is not mainly caused by clipping negative predictions.",
                "The evidence points to the graph/forecasting procedure itself, with the limitation that some graph-regularized runs saved only aggregate summaries rather than cell-level prediction arrays.",
            ]
        else:
            conclusion = [
                "Clipping changes at least one cached graph prediction output.",
                "Do not attribute graph-model gains to graph regularization alone until the before/after metric differences are reviewed.",
                "A large clipping-driven improvement would support count-aware follow-up models such as non-negative or Poisson tensor completion, but those models are outside Phase 2.",
            ]

    md_lines.extend(["", "## Conclusion", ""])
    md_lines.extend(conclusion)
    md_text = "\n".join(md_lines) + "\n"
    (output_dir / "clipping_summary.md").write_text(md_text, encoding="utf-8")

    lines = [
        "NYC Taxi Forecasting Improvement Plan - Phase 2 Clipping Diagnostic",
        "",
        "Scope:",
        "  Lightweight diagnostic only.",
        "  No models were retrained.",
        "  The full benchmark was not rerun.",
        "  The forecasting pipeline was not changed.",
        "",
        f"Actuals used for metric calculation: {actual_path}",
        "",
        "Existing graph prediction outputs analyzed:",
    ]
    if analysis.empty:
        lines.append("  None found.")
    else:
        for row in analysis.itertuples(index=False):
            lines.append(f"  {row.model}: {row.prediction_source}")

    lines.extend(["", "Graph model output directories without saved cell-level prediction arrays:"])
    for item in GRAPH_MODEL_OUTPUTS_WITHOUT_PREDICTIONS:
        lines.append(f"  {item}")

    if not analysis.empty:
        lines.extend(["", "Model | Before clipping | After clipping:", analysis[summary_cols].to_string(index=False)])
        lines.extend(["", "Metrics:", analysis[metric_cols].to_string(index=False)])

        max_negative = int(analysis["negative_count_before_clipping"].max())
        max_change = float(analysis["total_predicted_demand_change_after_clipping"].abs().max())
        lines.extend(["", "Conclusion:"])
        if max_negative == 0 and max_change == 0.0:
            lines.append(
                "  For the cached graph prediction arrays available in this repository, clipping is a no-op."
            )
            lines.append(
                "  Negative prediction count is zero, total predicted demand is unchanged, and before/after metrics are identical."
            )
            lines.append(
                "  Therefore, the current improvement visible in these cached graph outputs is not mainly caused by clipping negative predictions."
            )
            lines.append(
                "  The remaining evidence points to the graph/forecasting procedure itself, subject to the limitation that some graph runs saved only aggregate summaries rather than cell-level predictions."
            )
        else:
            lines.append(
                "  Clipping changes at least one cached graph prediction output. Compare before/after metrics before attributing gains to graph regularization."
            )
    else:
        lines.extend(
            [
                "",
                "Conclusion:",
                "  The current artifacts do not contain saved graph prediction arrays, so clipping effects cannot be evaluated without regenerating predictions.",
            ]
        )

    (output_dir / "clipping_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    actual_path = resolve_february_parquet(args.data_dir)
    print(f"Loading February actuals: {actual_path}")
    sparse_actual = load_actual_february(actual_path)
    actual = actual_aggregates(*sparse_actual)

    rows = []
    for output in GRAPH_PREDICTION_OUTPUTS:
        if not output.path.exists():
            print(f"Skipping missing prediction output: {output.path}")
            continue
        print(f"Analyzing {output.model}: {output.path}")
        rows.append(analyze_output(output, actual, sparse_actual))

    analysis = pd.DataFrame(rows)
    analysis.to_csv(output_dir / "clipping_analysis.csv", index=False)
    plot_negative_fraction(analysis, output_dir)
    write_summary(analysis, output_dir, actual_path)

    print("")
    print("Clipping analysis")
    print(analysis.to_string(index=False))
    print("")
    print(f"Saved Phase 2 outputs to: {output_dir}")


if __name__ == "__main__":
    main()
