#!/usr/bin/env python3
"""Seasonal year-over-year baseline with pre-policy placebo evaluation."""

from __future__ import annotations

import argparse
import calendar
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import nyc_congestion_pricing_continuous_time_tensor_completion as tensor_model


REQUIRED_COLUMNS = ["tpep_pickup_datetime", "PULocationID", "DOLocationID"]
BLOCK_LABELS = {name: values["label"] for name, values in tensor_model.BLOCKS.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/audited_seasonal_baseline")
    )
    return parser.parse_args()


def month_range(start: str, end: str) -> list[str]:
    periods = pd.period_range(start, end, freq="M")
    return [str(period) for period in periods]


def load_month_counts(path: Path, month: str) -> dict[str, float | int | str]:
    frame = pd.read_parquet(path, columns=REQUIRED_COLUMNS)
    raw_rows = len(frame)
    timestamp = pd.to_datetime(frame["tpep_pickup_datetime"], errors="coerce")
    pickup = pd.to_numeric(frame["PULocationID"], errors="coerce")
    dropoff = pd.to_numeric(frame["DOLocationID"], errors="coerce")
    period = pd.Period(month, freq="M")
    start = period.start_time
    end = (period + 1).start_time
    valid = (
        timestamp.notna()
        & pickup.between(1, tensor_model.N_ZONES)
        & dropoff.between(1, tensor_model.N_ZONES)
        & timestamp.ge(start)
        & timestamp.lt(end)
    )
    pickup_ids = pickup[valid].astype(np.int64).to_numpy()
    dropoff_ids = dropoff[valid].astype(np.int64).to_numpy()
    pickup_inside = np.isin(pickup_ids, tensor_model.CRZ_LOCATION_IDS)
    dropoff_inside = np.isin(dropoff_ids, tensor_model.CRZ_LOCATION_IDS)
    block_masks = {
        "A": pickup_inside & dropoff_inside,
        "B": ~pickup_inside & dropoff_inside,
        "C": pickup_inside & ~dropoff_inside,
        "D": ~pickup_inside & ~dropoff_inside,
    }
    result: dict[str, float | int | str] = {
        "month": month,
        "raw_rows": raw_rows,
        "valid_trips": int(valid.sum()),
        "dropped_rows": int(raw_rows - valid.sum()),
        "days": calendar.monthrange(period.year, period.month)[1],
    }
    for block, mask in block_masks.items():
        result[f"block_{block}_trips"] = int(mask.sum())
    return result


def seasonal_ratio_prediction(
    monthly: pd.DataFrame, target: str, calibration: str
) -> dict[str, float | str]:
    indexed = monthly.set_index("month")
    target_period = pd.Period(target, freq="M")
    calibration_period = pd.Period(calibration, freq="M")
    prior_target = str(target_period - 12)
    prior_calibration = str(calibration_period - 12)
    needed = [target, calibration, prior_target, prior_calibration]
    missing = [month for month in needed if month not in indexed.index]
    if missing:
        raise ValueError(f"Missing months for {target}: {missing}")

    calibration_actual = float(indexed.loc[calibration, "valid_trips"])
    calibration_prior = float(indexed.loc[prior_calibration, "valid_trips"])
    scale = calibration_actual / calibration_prior
    predicted = float(indexed.loc[prior_target, "valid_trips"]) * scale
    actual = float(indexed.loc[target, "valid_trips"])
    error = predicted - actual
    row: dict[str, float | str] = {
        "target_month": target,
        "calibration_month": calibration,
        "prior_year_target_month": prior_target,
        "prior_year_calibration_month": prior_calibration,
        "calibration_ratio": scale,
        "predicted_trips": predicted,
        "actual_trips": actual,
        "error_predicted_minus_actual": error,
        "signed_percentage_error": tensor_model.safe_pct(error, actual),
        "absolute_percentage_error": abs(tensor_model.safe_pct(error, actual)),
    }
    for block in BLOCK_LABELS:
        block_prediction = float(indexed.loc[prior_target, f"block_{block}_trips"]) * scale
        block_actual = float(indexed.loc[target, f"block_{block}_trips"])
        row[f"block_{block}_predicted"] = block_prediction
        row[f"block_{block}_actual"] = block_actual
        row[f"block_{block}_difference"] = block_prediction - block_actual
    return row


def empirical_actual_interval(prediction: float, errors_pct: np.ndarray) -> tuple[float, float]:
    """Invert empirical signed percentage errors into an actual-count interval."""
    low_error, high_error = np.quantile(errors_pct / 100.0, [0.025, 0.975])
    candidates = np.array(
        [prediction / (1.0 + low_error), prediction / (1.0 + high_error)], dtype=float
    )
    return float(candidates.min()), float(candidates.max())


def plot_placebos(placebos: pd.DataFrame, output_dir: Path) -> None:
    labels = placebos["target_month"].tolist()
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(positions, placebos["actual_trips"], marker="o", label="Observed")
    ax.plot(positions, placebos["predicted_trips"], marker="o", label="Seasonal baseline")
    ax.set_xticks(positions, labels, rotation=45, ha="right")
    ax.set_ylabel("Valid yellow-taxi trips")
    ax.set_title("Pre-policy rolling placebo forecasts")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "placebo_predicted_vs_observed.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    months = month_range("2023-01", "2025-02")
    rows = []
    for month in months:
        path = data_dir / f"yellow_tripdata_{month}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run scripts/download_tlc_data.py first")
        print(f"Reading {path.name}", flush=True)
        rows.append(load_month_counts(path, month))
    monthly = pd.DataFrame(rows)
    monthly.to_csv(output_dir / "monthly_valid_trip_counts.csv", index=False)

    placebo_rows = []
    for target_period in pd.period_range("2024-02", "2024-12", freq="M"):
        target = str(target_period)
        calibration = str(target_period - 1)
        placebo_rows.append(seasonal_ratio_prediction(monthly, target, calibration))
    placebos = pd.DataFrame(placebo_rows)
    placebos.to_csv(output_dir / "prepolicy_placebo_metrics.csv", index=False)
    plot_placebos(placebos, output_dir)

    # January 2025 is post-treatment after January 4, so December is the last
    # uncontaminated complete calibration month for the February estimate.
    counterfactual = seasonal_ratio_prediction(monthly, "2025-02", "2024-12")
    errors = placebos["signed_percentage_error"].to_numpy(float)
    interval_low, interval_high = empirical_actual_interval(
        float(counterfactual["predicted_trips"]), errors
    )
    counterfactual.update(
        {
            "policy_start": str(tensor_model.POLICY_START),
            "training_uses_post_policy_data": False,
            "placebo_months": len(placebos),
            "placebo_mape": float(placebos["absolute_percentage_error"].mean()),
            "placebo_median_ape": float(placebos["absolute_percentage_error"].median()),
            "empirical_95_interval_low": interval_low,
            "empirical_95_interval_high": interval_high,
            "interval_note": "Diagnostic interval from 11 pre-policy monthly placebo errors",
        }
    )
    summary = pd.DataFrame([counterfactual])
    summary.to_csv(output_dir / "february_2025_counterfactual.csv", index=False)
    (output_dir / "summary.txt").write_text(summary.to_string(index=False) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
