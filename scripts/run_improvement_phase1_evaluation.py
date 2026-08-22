#!/usr/bin/env python3
"""
Phase 1 reporting-only evaluation for NYC taxi forecasting improvements.

This script adds or refreshes the lightweight weekday mean baseline and compares
it with cached balanced seasonal-graph metrics. It does not retrain the balanced
model or run the full benchmark.
"""

from __future__ import annotations

import argparse
import os
import sys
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import nyc_congestion_pricing_continuous_time_tensor_completion as balanced_model


MONTH_FILES = {
    "2024-09": "yellow_tripdata_2024-09.parquet",
    "2024-10": "yellow_tripdata_2024-10.parquet",
    "2024-11": "yellow_tripdata_2024-11.parquet",
    "2024-12": "yellow_tripdata_2024-12.parquet",
    "2025-01": "yellow_tripdata_2025-01.parquet",
}
TLC_TRIP_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/{filename}"
N_ZONES = 265
LOCATION_IDS = np.arange(1, N_ZONES + 1, dtype=np.int64)
REQUIRED_COLUMNS = ["tpep_pickup_datetime", "PULocationID", "DOLocationID"]
EPS = 1e-9

VALIDATION_FOLDS = [
    {
        "fold": "backtest_december_2024",
        "train_months": ["2024-09", "2024-10", "2024-11"],
        "target_month": "2024-12",
    },
    {
        "fold": "backtest_january_2025",
        "train_months": ["2024-09", "2024-10", "2024-11", "2024-12"],
        "target_month": "2025-01",
    },
]


@dataclass
class SparseMonth:
    month: str
    start: pd.Timestamp
    hours: int
    pickup: np.ndarray
    dropoff: np.ndarray
    time_index: np.ndarray
    values: np.ndarray
    raw_rows: int
    valid_rows: int
    dropped_rows: int

    @property
    def total_trips(self) -> float:
        return float(self.values.sum())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 reporting-only weekday mean comparison."
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR.parent / "outputs" / "improvement_phase1",
    )
    parser.add_argument(
        "--download-missing",
        action="store_true",
        help="Download missing TLC parquet files into --data-dir.",
    )
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--lambda-reg", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.0)
    parser.add_argument("--temporal-lag-order", type=int, default=3)
    parser.add_argument("--differencing-lag", type=int, default=24)
    parser.add_argument("--temporal-ridge", type=float, default=1.0)
    parser.add_argument("--alpha-rec", type=float, default=1.0)
    parser.add_argument("--alpha-spatial", type=float, default=1.0)
    parser.add_argument("--alpha-temporal", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--fold",
        choices=[fold["fold"] for fold in VALIDATION_FOLDS],
        default=None,
        help="Run only one validation fold.",
    )
    return parser.parse_args()


def month_start(month: str) -> pd.Timestamp:
    return pd.Period(month, freq="M").to_timestamp()


def month_hours(month: str) -> int:
    start = month_start(month)
    return int(((start + pd.offsets.MonthBegin(1)) - start).total_seconds() // 3600)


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


def download_file(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response:
        with tmp_path.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    tmp_path.replace(path)


def resolve_parquet_paths(data_dir: Path | None, download_missing: bool) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    missing = []
    search_dirs = candidate_data_dirs(data_dir)
    download_dir = (data_dir.expanduser().resolve() if data_dir else Path("/private/tmp/nyc_taxi_phase1_data"))
    for month, filename in MONTH_FILES.items():
        found = next((directory / filename for directory in search_dirs if (directory / filename).exists()), None)
        if found is None and download_missing:
            found = download_dir / filename
            if not found.exists():
                print(f"Downloading {filename} to {found}")
                download_file(TLC_TRIP_URL.format(filename=filename), found)
        if found is None:
            missing.append(filename)
        else:
            paths[month] = found
    if missing:
        raise FileNotFoundError(
            "Missing parquet files:\n"
            + "\n".join(f"  - {item}" for item in missing)
            + "\nUse --data-dir or --download-missing."
        )
    return paths


def load_month(month: str, parquet_path: Path) -> SparseMonth:
    df = pd.read_parquet(parquet_path, columns=REQUIRED_COLUMNS)
    raw_rows = len(df)
    clean = df.copy()
    clean["pickup_datetime"] = pd.to_datetime(clean["tpep_pickup_datetime"], errors="coerce")
    clean["PULocationID"] = pd.to_numeric(clean["PULocationID"], errors="coerce")
    clean["DOLocationID"] = pd.to_numeric(clean["DOLocationID"], errors="coerce")
    clean = clean.dropna(subset=["pickup_datetime", "PULocationID", "DOLocationID"])
    start = month_start(month)
    end = start + pd.offsets.MonthBegin(1)
    clean = clean[(clean["pickup_datetime"] >= start) & (clean["pickup_datetime"] < end)].copy()
    clean["PULocationID"] = clean["PULocationID"].astype(int)
    clean["DOLocationID"] = clean["DOLocationID"].astype(int)
    clean = clean[
        clean["PULocationID"].between(1, N_ZONES)
        & clean["DOLocationID"].between(1, N_ZONES)
    ].copy()
    clean["time_index"] = ((clean["pickup_datetime"] - start).dt.total_seconds() // 3600).astype(np.int64)
    grouped = (
        clean.groupby(["PULocationID", "DOLocationID", "time_index"], observed=True)
        .size()
        .reset_index(name="trip_count")
    )
    return SparseMonth(
        month=month,
        start=start,
        hours=month_hours(month),
        pickup=grouped["PULocationID"].to_numpy(np.int64) - 1,
        dropoff=grouped["DOLocationID"].to_numpy(np.int64) - 1,
        time_index=grouped["time_index"].to_numpy(np.int64),
        values=grouped["trip_count"].to_numpy(np.float32),
        raw_rows=raw_rows,
        valid_rows=len(clean),
        dropped_rows=raw_rows - len(clean),
    )


def fold_sparse(months: dict[str, SparseMonth], fold: dict) -> tuple[balanced_model.SparseTensor, balanced_model.SparseTensor, pd.Timestamp, int, int]:
    train_months = fold["train_months"]
    target_month = fold["target_month"]
    start = months[train_months[0]].start
    train_parts = []
    offset = 0
    for month in train_months:
        item = months[month]
        train_parts.append(
            balanced_model.SparseTensor(
                pickup=item.pickup,
                dropoff=item.dropoff,
                time_index=item.time_index + offset,
                values=item.values,
                raw_rows=item.raw_rows,
                valid_rows=item.valid_rows,
                dropped_rows=item.dropped_rows,
            )
        )
        offset += item.hours
    target_offset = offset
    target = months[target_month]
    target_sparse = balanced_model.SparseTensor(
        pickup=target.pickup,
        dropoff=target.dropoff,
        time_index=target.time_index + target_offset,
        values=target.values,
        raw_rows=target.raw_rows,
        valid_rows=target.valid_rows,
        dropped_rows=target.dropped_rows,
    )
    return balanced_model.concatenate_sparse(train_parts), target_sparse, start, target_offset, target.hours


def configure_balanced_globals(fold_start: pd.Timestamp, train_hours: int, target_hours: int) -> None:
    total_hours = train_hours + target_hours
    balanced_model.TENSOR_START = fold_start
    balanced_model.N_TIME = total_hours
    balanced_model.TENSOR_SHAPE = (N_ZONES, N_ZONES, total_hours)
    balanced_model.TRAINING_TIME = np.arange(0, train_hours, dtype=np.int64)
    balanced_model.FEBRUARY_TIME = np.arange(train_hours, total_hours, dtype=np.int64)
    balanced_model.FEBRUARY_START_INDEX = train_hours


def actual_aggregates(actual: balanced_model.SparseTensor, target_start: int, target_hours: int) -> dict[str, np.ndarray]:
    day_index = (actual.time_index - target_start) // 24
    return {
        "daily": np.bincount(day_index, weights=actual.values, minlength=target_hours // 24).astype(np.float64),
        "pickup": np.bincount(actual.pickup, weights=actual.values, minlength=N_ZONES).astype(np.float64),
        "dropoff": np.bincount(actual.dropoff, weights=actual.values, minlength=N_ZONES).astype(np.float64),
        "od": np.bincount(
            actual.pickup * N_ZONES + actual.dropoff,
            weights=actual.values,
            minlength=N_ZONES * N_ZONES,
        ).reshape(N_ZONES, N_ZONES).astype(np.float64),
    }


def wape(predicted: np.ndarray, actual: np.ndarray) -> float:
    denom = float(np.sum(actual))
    return 100.0 * float(np.sum(np.abs(predicted - actual))) / denom if denom else np.nan


def poisson_deviance(predicted_total: float, actual_values: np.ndarray, pred_at_actual: np.ndarray, tensor_size: int) -> tuple[float, float]:
    y = actual_values.astype(np.float64)
    mu = np.maximum(pred_at_actual.astype(np.float64), EPS)
    total = 2.0 * (float(np.sum(y * np.log(y / mu))) - float(np.sum(y)) + float(predicted_total))
    return total / tensor_size, total


def metric_row(
    fold: dict,
    model_name: str,
    target_hours: int,
    predicted: dict[str, np.ndarray | float],
    actual: balanced_model.SparseTensor,
) -> dict:
    actual_aggs = actual_aggregates(actual, int(predicted["target_start"]), target_hours)
    mean_dev, total_dev = poisson_deviance(
        float(predicted["total"]),
        actual.values,
        np.asarray(predicted["at_actual"]),
        N_ZONES * N_ZONES * target_hours,
    )
    return {
        "fold": fold["fold"],
        "target_month": fold["target_month"],
        "train_months": ",".join(fold["train_months"]),
        "model": model_name,
        "daily_wape": wape(np.asarray(predicted["daily"]), actual_aggs["daily"]),
        "pickup_wape": wape(np.asarray(predicted["pickup"]), actual_aggs["pickup"]),
        "dropoff_wape": wape(np.asarray(predicted["dropoff"]), actual_aggs["dropoff"]),
        "od_wape": wape(np.asarray(predicted["od"]), actual_aggs["od"]),
        "poisson_deviance": mean_dev,
        "total_poisson_deviance": total_dev,
        "predicted_total_trips": float(predicted["total"]),
        "actual_total_trips": actual.total_trips,
        "target_hours": target_hours,
    }


def weekday_mean_predictions(
    train: balanced_model.SparseTensor,
    actual: balanced_model.SparseTensor,
    fold_start: pd.Timestamp,
    target_start: int,
    target_hours: int,
) -> dict[str, np.ndarray | float]:
    train_times = fold_start + pd.to_timedelta(train.time_index, unit="h")
    train_weekday = train_times.weekday.to_numpy(np.int64)
    train_hour = train_times.hour.to_numpy(np.int64)
    sums = np.zeros((7, 24, N_ZONES, N_ZONES), dtype=np.float32)
    np.add.at(sums, (train_weekday, train_hour, train.pickup, train.dropoff), train.values)

    train_hour_keys = np.arange(target_start, dtype=np.int64)
    train_key_times = fold_start + pd.to_timedelta(train_hour_keys, unit="h")
    counts = np.zeros((7, 24), dtype=np.float32)
    np.add.at(counts, (train_key_times.weekday.to_numpy(np.int64), train_key_times.hour.to_numpy(np.int64)), 1.0)
    means = sums / np.maximum(counts[:, :, None, None], 1.0)

    target_hours_abs = np.arange(target_start, target_start + target_hours, dtype=np.int64)
    target_times = fold_start + pd.to_timedelta(target_hours_abs, unit="h")
    target_weekday = target_times.weekday.to_numpy(np.int64)
    target_hour = target_times.hour.to_numpy(np.int64)

    daily = np.zeros(target_hours // 24, dtype=np.float64)
    pickup = np.zeros(N_ZONES, dtype=np.float64)
    dropoff = np.zeros(N_ZONES, dtype=np.float64)
    od = np.zeros((N_ZONES, N_ZONES), dtype=np.float64)
    total = 0.0
    for pos, (weekday, hour) in enumerate(zip(target_weekday, target_hour)):
        matrix = means[int(weekday), int(hour)].astype(np.float64, copy=False)
        matrix_total = float(matrix.sum())
        total += matrix_total
        daily[pos // 24] += matrix_total
        pickup += matrix.sum(axis=1)
        dropoff += matrix.sum(axis=0)
        od += matrix

    actual_times = fold_start + pd.to_timedelta(actual.time_index, unit="h")
    actual_weekday = actual_times.weekday.to_numpy(np.int64)
    actual_hour = actual_times.hour.to_numpy(np.int64)
    at_actual = means[actual_weekday, actual_hour, actual.pickup, actual.dropoff].astype(np.float64)
    return {
        "target_start": target_start,
        "daily": daily,
        "pickup": pickup,
        "dropoff": dropoff,
        "od": od,
        "at_actual": at_actual,
        "total": total,
    }


def cached_fold_metrics(output_dir: Path, fold_name: str) -> pd.DataFrame:
    candidates = [
        output_dir / f"phase1_evaluation_metrics_{fold_name}.csv",
        output_dir / "phase1_evaluation_metrics.csv",
        output_dir / "phase1_evaluation_metrics_partial.csv",
    ]
    rows = []
    for path in candidates:
        if not path.exists():
            continue
        data = pd.read_csv(path)
        if "fold" in data.columns and "model" in data.columns:
            rows.append(data[data["fold"] == fold_name])
    if not rows:
        return pd.DataFrame()
    combined = pd.concat(rows, ignore_index=True)
    return combined.drop_duplicates(subset=["fold", "model"], keep="last")


def comparison_tables(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_cols = ["daily_wape", "pickup_wape", "dropoff_wape", "od_wape", "poisson_deviance"]
    by_fold_rows = []
    for fold, group in metrics.groupby("fold", sort=False):
        row = {"fold": fold, "target_month": group["target_month"].iloc[0]}
        models = group.set_index("model")
        for metric in metric_cols:
            for model_name, data in models.iterrows():
                row[f"{model_name}_{metric}"] = float(data[metric])
            row[f"{metric}_winner"] = models[metric].astype(float).idxmin()
        by_fold_rows.append(row)
    by_fold = pd.DataFrame(by_fold_rows)

    summary_rows = []
    for model_name, group in metrics.groupby("model", sort=False):
        row = {"model": model_name, "statistic": "average"}
        row.update({metric: float(group[metric].mean()) for metric in metric_cols})
        summary_rows.append(row)
        row = {"model": model_name, "statistic": "std"}
        row.update({metric: float(group[metric].std(ddof=1)) for metric in metric_cols})
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)

    win_rows = []
    for metric in metric_cols:
        winners = by_fold[f"{metric}_winner"].value_counts()
        for model_name in metrics["model"].unique():
            win_rows.append(
                {
                    "metric": metric,
                    "model": model_name,
                    "fold_wins": int(winners.get(model_name, 0)),
                    "folds": int(by_fold.shape[0]),
                }
            )
    wins = pd.DataFrame(win_rows)
    return by_fold, summary, wins


def plot_metric_averages(summary: pd.DataFrame, output_dir: Path) -> None:
    average = summary[summary["statistic"] == "average"].set_index("model")
    metric_cols = ["daily_wape", "pickup_wape", "dropoff_wape", "od_wape", "poisson_deviance"]
    labels = ["Daily WAPE", "Pickup WAPE", "Dropoff WAPE", "OD WAPE", "Poisson deviance"]
    fig, axes = plt.subplots(1, len(metric_cols), figsize=(16, 4.5))
    colors = {"weekday_mean": "#4c78a8", "balanced_seasonal_graph": "#f58518"}
    for ax, metric, label in zip(axes, metric_cols, labels):
        data = average[metric]
        ax.bar(data.index, data.values, color=[colors.get(item, "#777777") for item in data.index])
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "phase1_average_metric_comparison.png", dpi=180)
    plt.close(fig)


def write_summary_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    by_fold: pd.DataFrame,
    summary: pd.DataFrame,
    wins: pd.DataFrame,
    runtimes: pd.DataFrame,
) -> None:
    lines = [
        "NYC Taxi Forecasting Improvement Plan - Phase 1 Summary",
        "",
        "Scope:",
        "  Reporting-only update. Forecasting model definitions and training code were not changed.",
        "  Weekday mean was added as a baseline and evaluated on the same rolling validation folds.",
        "",
        "Metrics:",
        "  WAPE values are percentages; lower is better.",
        "  Poisson deviance is mean Poisson deviance per OD-hour tensor entry; lower is better.",
        "",
        "Fold-level comparison:",
        by_fold.to_string(index=False),
        "",
        "Average and standard deviation:",
        summary.to_string(index=False),
        "",
        "Fold win counts:",
        wins.to_string(index=False),
        "",
        "Balanced model runtimes:",
        runtimes.to_string(index=False),
        "",
        "Interpretation:",
        "  Weekday mean can be stronger on aggregate/count metrics.",
        "  The balanced seasonal-graph model should be described as improving selected spatial forecasting metrics, not as globally dominant across metrics.",
    ]
    (output_dir / "summary_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = resolve_parquet_paths(args.data_dir, args.download_missing)
    months = {}
    for month, path in paths.items():
        print(f"Loading {month}: {path}", flush=True)
        months[month] = load_month(month, path)

    pd.DataFrame(
        [
            {
                "month": month,
                "parquet_path": str(paths[month]),
                "hours": months[month].hours,
                "raw_rows": months[month].raw_rows,
                "valid_rows": months[month].valid_rows,
                "dropped_rows": months[month].dropped_rows,
                "nonzero_od_hours": len(months[month].values),
                "total_trips": months[month].total_trips,
            }
            for month in MONTH_FILES
        ]
    ).to_csv(output_dir / "phase1_input_data_summary.csv", index=False)

    metric_rows = []
    runtime_rows = []
    selected_folds = [
        fold for fold in VALIDATION_FOLDS if args.fold is None or fold["fold"] == args.fold
    ]
    for fold in selected_folds:
        print(f"Running fold {fold['fold']}", flush=True)
        cached = cached_fold_metrics(output_dir, fold["fold"])
        train_sparse, actual, fold_start, target_start, target_hours = fold_sparse(months, fold)
        configure_balanced_globals(fold_start, target_start, target_hours)

        if "weekday_mean" in set(cached.get("model", [])):
            print("  reusing cached weekday_mean baseline", flush=True)
            metric_rows.extend(
                cached[cached["model"] == "weekday_mean"].to_dict("records")
            )
        else:
            print("  computing lightweight weekday_mean baseline", flush=True)
            weekday_pred = weekday_mean_predictions(train_sparse, actual, fold_start, target_start, target_hours)
            metric_rows.append(metric_row(fold, "weekday_mean", target_hours, weekday_pred, actual))

        balanced_cached = cached[cached.get("model", pd.Series(dtype=str)) == "balanced_seasonal_graph"]
        if balanced_cached.empty:
            raise RuntimeError(
                f"Cached balanced_seasonal_graph metrics are missing for {fold['fold']}. "
                "Phase 1 is reporting-only; run or provide the balanced benchmark separately."
            )
        print("  reusing cached balanced_seasonal_graph metrics", flush=True)
        metric_rows.extend(balanced_cached.to_dict("records"))
        pd.DataFrame(metric_rows).to_csv(
            output_dir / "phase1_evaluation_metrics_partial.csv", index=False
        )
        pd.DataFrame(runtime_rows).to_csv(
            output_dir / "phase1_balanced_model_runtimes_partial.csv", index=False
        )
        pd.DataFrame(metric_rows[-2:]).drop_duplicates(
            subset=["fold", "model"], keep="last"
        ).to_csv(
            output_dir / f"phase1_evaluation_metrics_{fold['fold']}.csv", index=False
        )

    metric_files = sorted(output_dir.glob("phase1_evaluation_metrics_backtest_*.csv"))
    runtime_files = sorted(output_dir.glob("phase1_balanced_model_runtimes_backtest_*.csv"))
    if metric_files:
        metrics = pd.concat([pd.read_csv(path) for path in metric_files], ignore_index=True)
        metrics = metrics.drop_duplicates(subset=["fold", "model"], keep="last")
    else:
        metrics = pd.DataFrame(metric_rows)
    if runtime_files:
        runtimes = pd.concat([pd.read_csv(path) for path in runtime_files], ignore_index=True)
        runtimes = runtimes.drop_duplicates(subset=["fold", "model"], keep="last")
    else:
        runtimes = pd.DataFrame(runtime_rows)
    by_fold, summary, wins = comparison_tables(metrics)

    metrics.to_csv(output_dir / "phase1_evaluation_metrics.csv", index=False)
    by_fold.to_csv(output_dir / "phase1_comparison_by_fold.csv", index=False)
    summary.to_csv(output_dir / "phase1_summary_statistics.csv", index=False)
    wins.to_csv(output_dir / "phase1_win_counts.csv", index=False)
    runtimes.to_csv(output_dir / "phase1_balanced_model_runtimes.csv", index=False)
    plot_metric_averages(summary, output_dir)
    write_summary_report(output_dir, metrics, by_fold, summary, wins, runtimes)

    print("")
    print("Phase 1 evaluation metrics")
    print(metrics.to_string(index=False))
    print("")
    print("Comparison by fold")
    print(by_fold.to_string(index=False))
    print("")
    print(f"Saved Phase 1 outputs to: {output_dir}")


if __name__ == "__main__":
    main()
