#!/usr/bin/env python3
"""Leakage-free rolling backtests for daily NYC taxi OD tensor forecasts.

The historical task mirrors the February 2025 counterfactual task: for every
target month, the model is cut off ``gap_days`` before the target and predicts
``horizon_days`` without observing any outcome on or after the cutoff.  The
implementation uses a sparse all-entry squared-error CP objective, optional
mobility-graph regularization on the two spatial factors, and a weekly graph
penalty on the daily factor.  Future daily factors are forecast only from
matching pre-cutoff weekdays.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache")
)

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar


REPO_DIR = Path(__file__).resolve().parents[1]
N_TAXI_ZONES = 265
REQUIRED_COLUMNS = ("tpep_pickup_datetime", "PULocationID", "DOLocationID")
DEFAULT_MAPPING = (
    REPO_DIR
    / "sparsity_aggregation"
    / "outputs"
    / "audited_aggregated_20zone_tensor"
    / "zone_to_20group_mapping.csv"
)


@dataclass(frozen=True)
class BacktestWindow:
    target_label: str
    cutoff: pd.Timestamp
    training_start: pd.Timestamp
    training_end_exclusive: pd.Timestamp
    target_start: pd.Timestamp
    target_end_exclusive: pd.Timestamp


@dataclass(frozen=True)
class ModelConfig:
    rank: int
    spatial_alpha: float
    temporal_alpha: float
    train_days: int
    seed: int
    iterations: int
    recency_half_life_days: float

    @property
    def spec_name(self) -> str:
        return (
            f"cp_r{self.rank}_s{self.spatial_alpha:g}_t{self.temporal_alpha:g}"
            f"_w{self.train_days}"
        )

    @property
    def name(self) -> str:
        return f"{self.spec_name}_seed{self.seed}"


@dataclass
class SparseDailyTensor:
    pickup: np.ndarray
    dropoff: np.ndarray
    day: np.ndarray
    values: np.ndarray
    dates: pd.DatetimeIndex
    n_zones: int
    value_scale: float

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.n_zones, self.n_zones, len(self.dates)


@dataclass
class Graph:
    adjacency: np.ndarray
    degree: np.ndarray


@dataclass
class CPFit:
    pickup_factor: np.ndarray
    dropoff_factor: np.ndarray
    time_factor: np.ndarray
    initial_loss: float
    final_loss: float
    iterations: int
    runtime_seconds: float
    graph_edges: int


def parse_number_list(values: list[str], cast) -> list:
    parsed = []
    for value in values:
        parsed.extend(cast(item) for item in value.split(",") if item.strip())
    return parsed


def inclusive_months(start: str, end: str) -> list[str]:
    periods = pd.period_range(start=start, end=end, freq="M")
    return [str(period) for period in periods]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_DIR / "data" / "raw")
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--zone-level", choices=("20", "265"), default="20")
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_DIR / "outputs" / "rolling_tensor_backtest")
    parser.add_argument("--data-start", default="2022-01-01")
    parser.add_argument("--data-end", default="2025-02-28")
    parser.add_argument("--target-start", default="2023-02")
    parser.add_argument("--target-end", default="2023-12")
    parser.add_argument("--gap-days", type=int, default=27)
    parser.add_argument("--horizon-days", type=int, default=28)
    parser.add_argument("--ranks", nargs="+", default=["4", "8", "12", "16"])
    parser.add_argument("--spatial-alphas", nargs="+", default=["0", "0.01", "0.1"])
    parser.add_argument("--temporal-alphas", nargs="+", default=["0", "0.01", "0.1"])
    parser.add_argument("--train-days", nargs="+", default=["35", "91", "182", "365"])
    parser.add_argument("--seeds", nargs="+", default=["101"])
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--recency-half-life-days", type=float, default=0.0)
    parser.add_argument("--include-baselines", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--calendar-ridge", type=float, default=1.0)
    parser.add_argument("--calibration-train-days", type=int, default=365)
    parser.add_argument(
        "--include-calibrated-cp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also score CP OD shares after matching calendar-ridge daily totals.",
    )
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()
    args.ranks = parse_number_list(args.ranks, int)
    args.spatial_alphas = parse_number_list(args.spatial_alphas, float)
    args.temporal_alphas = parse_number_list(args.temporal_alphas, float)
    args.train_days = parse_number_list(args.train_days, int)
    args.seeds = parse_number_list(args.seeds, int)
    if min(args.ranks) <= 0 or min(args.train_days) < 14 or args.iterations <= 0:
        parser.error("ranks and iterations must be positive; train-days must be at least 14")
    if min(args.spatial_alphas) < 0 or min(args.temporal_alphas) < 0:
        parser.error("regularization weights must be nonnegative")
    if args.calendar_ridge < 0:
        parser.error("calendar-ridge must be nonnegative")
    if args.calibration_train_days < 30:
        parser.error("calibration-train-days must be at least 30")
    if args.gap_days < 0 or args.horizon_days <= 0:
        parser.error("gap-days must be nonnegative and horizon-days positive")
    if args.checkpoint_every <= 0:
        parser.error("checkpoint-every must be positive")
    if args.cache_path is None:
        args.cache_path = (
            REPO_DIR
            / "data"
            / "processed"
            / f"daily_od_{args.zone_level}zone_2022_2025.parquet"
        )
    return args


def make_backtest_window(
    target_month: str, train_days: int, gap_days: int = 27, horizon_days: int = 28
) -> BacktestWindow:
    target_start = pd.Period(target_month, freq="M").start_time.normalize()
    cutoff = target_start - pd.Timedelta(days=gap_days)
    training_start = cutoff - pd.Timedelta(days=train_days)
    target_end = target_start + pd.Timedelta(days=horizon_days)
    window = BacktestWindow(
        target_label=target_month,
        cutoff=cutoff,
        training_start=training_start,
        training_end_exclusive=cutoff,
        target_start=target_start,
        target_end_exclusive=target_end,
    )
    validate_window(window, gap_days, horizon_days)
    return window


def validate_window(window: BacktestWindow, gap_days: int, horizon_days: int) -> None:
    if not window.training_start < window.training_end_exclusive:
        raise ValueError("empty training window")
    if window.training_end_exclusive > window.target_start:
        raise ValueError("training overlaps target")
    if window.target_start - window.cutoff != pd.Timedelta(days=gap_days):
        raise ValueError("cutoff-to-target gap does not match requested gap")
    if window.target_end_exclusive - window.target_start != pd.Timedelta(days=horizon_days):
        raise ValueError("target horizon does not match requested horizon")


def load_zone_mapping(path: Path, zone_level: str) -> tuple[np.ndarray, int]:
    if zone_level == "265":
        return np.arange(N_TAXI_ZONES, dtype=np.int64), N_TAXI_ZONES
    mapping = pd.read_csv(path)
    expected = set(range(1, N_TAXI_ZONES + 1))
    if set(mapping["LocationID"].astype(int)) != expected:
        raise ValueError("20-zone mapping must contain each LocationID from 1 through 265")
    if mapping.groupby("aggregated_group_id")["is_inside_crz"].nunique().max() != 1:
        raise ValueError("20-zone mapping mixes CRZ and non-CRZ zones")
    ordered = mapping.sort_values("LocationID")
    groups = ordered["aggregated_group_id"].to_numpy(np.int64) - 1
    return groups, int(groups.max() + 1)


def parquet_months(data_start: str, data_end: str) -> list[str]:
    start = pd.Timestamp(data_start).to_period("M")
    end = pd.Timestamp(data_end).to_period("M")
    return [str(period) for period in pd.period_range(start, end, freq="M")]


def construct_daily_cache(
    data_dir: Path,
    cache_path: Path,
    mapping: np.ndarray,
    data_start: str,
    data_end: str,
) -> pd.DataFrame:
    start = pd.Timestamp(data_start).normalize()
    end_exclusive = pd.Timestamp(data_end).normalize() + pd.Timedelta(days=1)
    parts: list[pd.DataFrame] = []
    for month in parquet_months(data_start, data_end):
        path = data_dir / f"yellow_tripdata_{month}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"missing required input: {path}")
        raw = pd.read_parquet(path, columns=list(REQUIRED_COLUMNS))
        timestamp = pd.to_datetime(raw["tpep_pickup_datetime"], errors="coerce")
        pickup = pd.to_numeric(raw["PULocationID"], errors="coerce")
        dropoff = pd.to_numeric(raw["DOLocationID"], errors="coerce")
        nominal_start = pd.Period(month, freq="M").start_time
        nominal_end = nominal_start + pd.offsets.MonthBegin(1)
        valid = (
            timestamp.notna()
            & pickup.between(1, N_TAXI_ZONES)
            & dropoff.between(1, N_TAXI_ZONES)
            & timestamp.ge(nominal_start)
            & timestamp.lt(nominal_end)
            & timestamp.ge(start)
            & timestamp.lt(end_exclusive)
        )
        frame = pd.DataFrame(
            {
                "date": timestamp.loc[valid].dt.floor("D").to_numpy(),
                "pickup": mapping[pickup.loc[valid].astype(np.int64).to_numpy() - 1],
                "dropoff": mapping[dropoff.loc[valid].astype(np.int64).to_numpy() - 1],
            }
        )
        part = (
            frame.groupby(["date", "pickup", "dropoff"], observed=True)
            .size()
            .rename("trips")
            .reset_index()
        )
        parts.append(part)
        print(
            f"cached source {month}: raw={len(raw):,}, valid={int(valid.sum()):,}, daily_cells={len(part):,}",
            flush=True,
        )
    daily = (
        pd.concat(parts, ignore_index=True)
        .groupby(["date", "pickup", "dropoff"], observed=True, as_index=False)["trips"]
        .sum()
        .sort_values(["date", "pickup", "dropoff"])
        .reset_index(drop=True)
    )
    daily["pickup"] = daily["pickup"].astype(np.int16)
    daily["dropoff"] = daily["dropoff"].astype(np.int16)
    daily["trips"] = daily["trips"].astype(np.int32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(cache_path, index=False)
    return daily


def load_daily_data(args: argparse.Namespace) -> tuple[pd.DataFrame, int]:
    mapping, n_zones = load_zone_mapping(args.mapping, args.zone_level)
    if args.cache_path.exists() and not args.rebuild_cache:
        daily = pd.read_parquet(args.cache_path)
        daily["date"] = pd.to_datetime(daily["date"])
    else:
        daily = construct_daily_cache(
            args.data_dir, args.cache_path, mapping, args.data_start, args.data_end
        )
    start = pd.Timestamp(args.data_start)
    end = pd.Timestamp(args.data_end) + pd.Timedelta(days=1)
    if daily["date"].min() > start or daily["date"].max() < end - pd.Timedelta(days=1):
        raise ValueError(
            "daily cache does not cover the requested range; rerun with --rebuild-cache"
        )
    daily = daily[daily["date"].between(start, end, inclusive="left")].copy()
    if daily.empty:
        raise ValueError("daily cache contains no rows in the requested data range")
    if int(daily[["pickup", "dropoff"]].to_numpy().max()) >= n_zones:
        raise ValueError("cache zone indices do not match --zone-level")
    return daily, n_zones


def sparse_training_tensor(
    daily: pd.DataFrame,
    window: BacktestWindow,
    n_zones: int,
    normalize_daily_shares: bool = False,
) -> SparseDailyTensor:
    dates = pd.date_range(
        window.training_start,
        window.training_end_exclusive - pd.Timedelta(days=1),
        freq="D",
    )
    selected = daily[
        daily["date"].ge(window.training_start)
        & daily["date"].lt(window.training_end_exclusive)
    ].copy()
    day_lookup = pd.Series(np.arange(len(dates), dtype=np.int64), index=dates)
    selected["day"] = selected["date"].map(day_lookup)
    if selected["day"].isna().any():
        raise ValueError("failed to map training dates")
    values = selected["trips"].to_numpy(np.float64)
    if normalize_daily_shares:
        day_index = selected["day"].to_numpy(np.int64)
        daily_totals = np.bincount(
            day_index, weights=values, minlength=len(dates)
        )
        if np.any(daily_totals <= 0):
            raise ValueError("cannot normalize daily shares when a training day has zero trips")
        values = values / daily_totals[day_index]
    scale = float(np.percentile(values[values > 0], 99)) if np.any(values > 0) else 1.0
    scale = scale if np.isfinite(scale) and scale > 0 else 1.0
    return SparseDailyTensor(
        pickup=selected["pickup"].to_numpy(np.int64),
        dropoff=selected["dropoff"].to_numpy(np.int64),
        day=selected["day"].to_numpy(np.int64),
        values=values / scale,
        dates=dates,
        n_zones=n_zones,
        value_scale=scale,
    )


def dense_actual(
    daily: pd.DataFrame, start: pd.Timestamp, end_exclusive: pd.Timestamp, n_zones: int
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    dates = pd.date_range(start, end_exclusive - pd.Timedelta(days=1), freq="D")
    cube = np.zeros((n_zones, n_zones, len(dates)), dtype=np.float64)
    selected = daily[daily["date"].ge(start) & daily["date"].lt(end_exclusive)]
    day_lookup = pd.Series(np.arange(len(dates), dtype=np.int64), index=dates)
    day = selected["date"].map(day_lookup).to_numpy(np.int64)
    np.add.at(
        cube,
        (
            selected["pickup"].to_numpy(np.int64),
            selected["dropoff"].to_numpy(np.int64),
            day,
        ),
        selected["trips"].to_numpy(np.float64),
    )
    return cube, dates


def normalize_cp(
    pickup: np.ndarray, dropoff: np.ndarray, time_factor: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eps = 1e-12
    for column in range(pickup.shape[1]):
        norms = np.array(
            [
                np.linalg.norm(pickup[:, column]),
                np.linalg.norm(dropoff[:, column]),
                np.linalg.norm(time_factor[:, column]),
            ],
            dtype=np.float64,
        )
        norms = np.maximum(norms, eps)
        common = float(np.prod(norms) ** (1.0 / 3.0))
        pickup[:, column] *= common / norms[0]
        dropoff[:, column] *= common / norms[1]
        time_factor[:, column] *= common / norms[2]
    return pickup, dropoff, time_factor


def sparse_predictions(
    tensor: SparseDailyTensor,
    pickup: np.ndarray,
    dropoff: np.ndarray,
    time_factor: np.ndarray,
) -> np.ndarray:
    return np.sum(
        pickup[tensor.pickup]
        * dropoff[tensor.dropoff]
        * time_factor[tensor.day],
        axis=1,
    )


def cp_squared_norm(pickup: np.ndarray, dropoff: np.ndarray, time_factor: np.ndarray) -> float:
    return float(
        np.sum((pickup.T @ pickup) * (dropoff.T @ dropoff) * (time_factor.T @ time_factor))
    )


def graph_penalty(factor: np.ndarray, graph: Graph | None) -> float:
    if graph is None:
        return 0.0
    return max(
        float(
            np.sum(graph.degree[:, None] * factor * factor)
            - np.sum(factor * (graph.adjacency @ factor))
        ),
        0.0,
    )


def weekly_penalty(time_factor: np.ndarray) -> float:
    if len(time_factor) <= 7:
        return 0.0
    difference = time_factor[7:] - time_factor[:-7]
    return 0.5 * float(np.sum(difference * difference))


def build_mobility_graph(tensor: SparseDailyTensor) -> Graph:
    n = tensor.n_zones
    flat = tensor.pickup * n + tensor.dropoff
    weights = np.bincount(flat, weights=tensor.values, minlength=n * n).reshape(n, n)
    adjacency = weights + weights.T
    np.fill_diagonal(adjacency, 0.0)
    adjacency = np.log1p(adjacency)
    raw_degree = adjacency.sum(axis=1)
    inv_sqrt = np.zeros_like(raw_degree)
    positive = raw_degree > 0
    inv_sqrt[positive] = 1.0 / np.sqrt(raw_degree[positive])
    adjacency = adjacency * inv_sqrt[:, None] * inv_sqrt[None, :]
    degree = adjacency.sum(axis=1)
    return Graph(adjacency=adjacency, degree=degree)


def mttkrp(
    tensor: SparseDailyTensor,
    pickup: np.ndarray,
    dropoff: np.ndarray,
    time_factor: np.ndarray,
    mode: int,
) -> np.ndarray:
    rank = pickup.shape[1]
    size = tensor.shape[mode]
    result = np.zeros((size, rank), dtype=np.float64)
    for component in range(rank):
        if mode == 0:
            weight = tensor.values * dropoff[tensor.dropoff, component] * time_factor[tensor.day, component]
            index = tensor.pickup
        elif mode == 1:
            weight = tensor.values * pickup[tensor.pickup, component] * time_factor[tensor.day, component]
            index = tensor.dropoff
        elif mode == 2:
            weight = tensor.values * pickup[tensor.pickup, component] * dropoff[tensor.dropoff, component]
            index = tensor.day
        else:
            raise ValueError(f"unsupported mode: {mode}")
        result[:, component] = np.bincount(index, weights=weight, minlength=size)
    return result


def reconstruction_loss(
    tensor: SparseDailyTensor,
    pickup: np.ndarray,
    dropoff: np.ndarray,
    time_factor: np.ndarray,
) -> float:
    observed = tensor.values
    predicted = sparse_predictions(tensor, pickup, dropoff, time_factor)
    loss = 0.5 * (
        float(observed @ observed)
        - 2.0 * float(observed @ predicted)
        + cp_squared_norm(pickup, dropoff, time_factor)
    )
    return max(loss, 0.0)


def total_loss(
    tensor: SparseDailyTensor,
    pickup: np.ndarray,
    dropoff: np.ndarray,
    time_factor: np.ndarray,
    graph: Graph | None,
    spatial_alpha: float,
    temporal_alpha: float,
) -> float:
    return (
        reconstruction_loss(tensor, pickup, dropoff, time_factor)
        + 0.5
        * spatial_alpha
        * (graph_penalty(pickup, graph) + graph_penalty(dropoff, graph))
        + temporal_alpha * weekly_penalty(time_factor)
    )


def fit_graph_cp(tensor: SparseDailyTensor, config: ModelConfig) -> CPFit:
    rng = np.random.default_rng(config.seed + config.rank * 10_007)
    n, _, n_days = tensor.shape
    pickup = rng.random((n, config.rank)) + 0.05
    dropoff = rng.random((n, config.rank)) + 0.05
    time_factor = rng.random((n_days, config.rank)) + 0.05
    pickup, dropoff, time_factor = normalize_cp(pickup, dropoff, time_factor)
    graph = build_mobility_graph(tensor) if config.spatial_alpha > 0 else None
    eps = 1e-10
    initial = total_loss(
        tensor,
        pickup,
        dropoff,
        time_factor,
        graph,
        config.spatial_alpha,
        config.temporal_alpha,
    )
    started = time.perf_counter()
    for _ in range(config.iterations):
        numerator = mttkrp(tensor, pickup, dropoff, time_factor, 0)
        denominator = pickup @ ((dropoff.T @ dropoff) * (time_factor.T @ time_factor))
        if graph is not None:
            numerator += config.spatial_alpha * (graph.adjacency @ pickup)
            denominator += config.spatial_alpha * graph.degree[:, None] * pickup
        pickup = np.maximum(pickup * numerator / np.maximum(denominator, eps), eps)

        numerator = mttkrp(tensor, pickup, dropoff, time_factor, 1)
        denominator = dropoff @ ((pickup.T @ pickup) * (time_factor.T @ time_factor))
        if graph is not None:
            numerator += config.spatial_alpha * (graph.adjacency @ dropoff)
            denominator += config.spatial_alpha * graph.degree[:, None] * dropoff
        dropoff = np.maximum(dropoff * numerator / np.maximum(denominator, eps), eps)

        numerator = mttkrp(tensor, pickup, dropoff, time_factor, 2)
        denominator = time_factor @ ((pickup.T @ pickup) * (dropoff.T @ dropoff))
        if config.temporal_alpha > 0:
            temporal_neighbors = np.zeros_like(time_factor)
            temporal_degree = np.zeros(n_days, dtype=np.float64)
            temporal_neighbors[7:] += time_factor[:-7]
            temporal_neighbors[:-7] += time_factor[7:]
            temporal_degree[7:] += 1.0
            temporal_degree[:-7] += 1.0
            numerator += config.temporal_alpha * temporal_neighbors
            denominator += config.temporal_alpha * temporal_degree[:, None] * time_factor
        time_factor = np.maximum(time_factor * numerator / np.maximum(denominator, eps), eps)
        pickup, dropoff, time_factor = normalize_cp(pickup, dropoff, time_factor)

    runtime = time.perf_counter() - started
    final = total_loss(
        tensor,
        pickup,
        dropoff,
        time_factor,
        graph,
        config.spatial_alpha,
        config.temporal_alpha,
    )
    graph_edges = int(np.count_nonzero(np.triu(graph.adjacency, 1))) if graph is not None else 0
    return CPFit(
        pickup_factor=pickup,
        dropoff_factor=dropoff,
        time_factor=time_factor,
        initial_loss=initial,
        final_loss=final,
        iterations=config.iterations,
        runtime_seconds=runtime,
        graph_edges=graph_edges,
    )


def forecast_daily_factors(
    fit: CPFit,
    training_dates: pd.DatetimeIndex,
    target_dates: pd.DatetimeIndex,
    half_life_days: float = 0.0,
) -> np.ndarray:
    result = np.zeros((len(target_dates), fit.time_factor.shape[1]), dtype=np.float64)
    age = (training_dates.max() - training_dates).days.to_numpy(dtype=np.float64)
    if half_life_days > 0:
        all_weights = np.exp2(-age / half_life_days)
    else:
        all_weights = np.ones(len(training_dates), dtype=np.float64)
    global_mean = np.average(fit.time_factor, axis=0, weights=all_weights)
    for index, date in enumerate(target_dates):
        mask = training_dates.dayofweek == date.dayofweek
        if np.any(mask):
            result[index] = np.average(
                fit.time_factor[mask], axis=0, weights=all_weights[mask]
            )
        else:
            result[index] = global_mean
    return np.maximum(result, 1e-10)


def predict_cp(
    fit: CPFit,
    tensor: SparseDailyTensor,
    target_dates: pd.DatetimeIndex,
    half_life_days: float,
) -> np.ndarray:
    future = forecast_daily_factors(
        fit, tensor.dates, target_dates, half_life_days=half_life_days
    )
    cube = np.zeros((tensor.n_zones, tensor.n_zones, len(target_dates)), dtype=np.float64)
    for day in range(len(target_dates)):
        cube[:, :, day] = (
            (fit.pickup_factor * future[day]) @ fit.dropoff_factor.T
        ) * tensor.value_scale
    return np.maximum(cube, 0.0)


def weekday_mean_baseline(
    daily: pd.DataFrame,
    window: BacktestWindow,
    n_zones: int,
    half_life_days: float = 0.0,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    training_cube, training_dates = dense_actual(
        daily, window.training_start, window.training_end_exclusive, n_zones
    )
    target_dates = pd.date_range(
        window.target_start, window.target_end_exclusive - pd.Timedelta(days=1), freq="D"
    )
    age = (training_dates.max() - training_dates).days.to_numpy(dtype=np.float64)
    weights = np.exp2(-age / half_life_days) if half_life_days > 0 else np.ones(len(age))
    prediction = np.zeros((n_zones, n_zones, len(target_dates)), dtype=np.float64)
    for index, date in enumerate(target_dates):
        mask = training_dates.dayofweek == date.dayofweek
        selected_weights = weights[mask]
        prediction[:, :, index] = np.average(
            training_cube[:, :, mask], axis=2, weights=selected_weights
        )
    return prediction, target_dates


def seasonal_yoy_baseline(
    daily: pd.DataFrame,
    window: BacktestWindow,
    n_zones: int,
) -> tuple[np.ndarray, pd.DatetimeIndex] | None:
    target_dates = pd.date_range(
        window.target_start, window.target_end_exclusive - pd.Timedelta(days=1), freq="D"
    )
    lagged_start = window.target_start - pd.Timedelta(days=364)
    lagged_end = window.target_end_exclusive - pd.Timedelta(days=364)
    calibration_end = window.cutoff
    calibration_start = calibration_end - pd.Timedelta(days=28)
    prior_calibration_start = calibration_start - pd.Timedelta(days=364)
    prior_calibration_end = calibration_end - pd.Timedelta(days=364)
    required_start = min(lagged_start, prior_calibration_start)
    if daily["date"].min() > required_start:
        return None
    lagged, _ = dense_actual(daily, lagged_start, lagged_end, n_zones)
    current_calibration = daily[
        daily["date"].ge(calibration_start) & daily["date"].lt(calibration_end)
    ]["trips"].sum()
    prior_calibration = daily[
        daily["date"].ge(prior_calibration_start)
        & daily["date"].lt(prior_calibration_end)
    ]["trips"].sum()
    if prior_calibration <= 0:
        return None
    return lagged * (float(current_calibration) / float(prior_calibration)), target_dates


def calendar_design(
    dates: pd.DatetimeIndex, reference_date: pd.Timestamp
) -> np.ndarray:
    day_number = (dates - reference_date).days.to_numpy(dtype=np.float64)
    annual_phase = 2.0 * np.pi * day_number / 365.2425
    weekday = dates.dayofweek.to_numpy()
    weekday_dummies = np.column_stack([weekday == value for value in range(7)]).astype(
        np.float64
    )
    harmonics = np.column_stack(
        [function(order * annual_phase) for order in (1, 2, 3) for function in (np.sin, np.cos)]
    )
    calendar = USFederalHolidayCalendar()
    holidays = calendar.holidays(start=dates.min(), end=dates.max())
    holiday = dates.normalize().isin(holidays).astype(np.float64)[:, None]
    trend = (day_number / 365.2425)[:, None]
    intercept = np.ones((len(dates), 1), dtype=np.float64)
    return np.column_stack([intercept, weekday_dummies, harmonics, trend, holiday])


def calendar_ridge_baseline(
    daily: pd.DataFrame,
    window: BacktestWindow,
    n_zones: int,
    ridge: float = 1.0,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    training_cube, training_dates = dense_actual(
        daily, window.training_start, window.training_end_exclusive, n_zones
    )
    target_dates = pd.date_range(
        window.target_start, window.target_end_exclusive - pd.Timedelta(days=1), freq="D"
    )
    reference = training_dates.min()
    design = calendar_design(training_dates, reference)
    target_design = calendar_design(target_dates, reference)
    outcomes = np.moveaxis(training_cube, 2, 0).reshape(len(training_dates), -1)
    penalty = ridge * np.eye(design.shape[1], dtype=np.float64)
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ outcomes)
    predicted = np.maximum(target_design @ coefficients, 0.0)
    return (
        np.moveaxis(predicted.reshape(len(target_dates), n_zones, n_zones), 0, 2),
        target_dates,
    )


def graph_calendar_ridge_baseline(
    daily: pd.DataFrame,
    window: BacktestWindow,
    n_zones: int,
    spatial_alpha: float,
    ridge: float = 1.0,
    weather: pd.DataFrame | None = None,
) -> tuple[np.ndarray, pd.DatetimeIndex, dict[str, float]]:
    """Fit calendar OD coefficients with pickup/drop-off graph smoothing.

    The graph eigendecomposition diagonalizes the two-sided penalty, reducing
    the convex problem to one small ridge solve for each pair of graph
    frequencies.
    """
    if spatial_alpha < 0 or ridge < 0:
        raise ValueError("graph-calendar penalties must be nonnegative")
    training_cube, training_dates = dense_actual(
        daily, window.training_start, window.training_end_exclusive, n_zones
    )
    target_dates = pd.date_range(
        window.target_start, window.target_end_exclusive - pd.Timedelta(days=1), freq="D"
    )
    reference = training_dates.min()
    design = calendar_design(training_dates, reference)
    target_design = calendar_design(target_dates, reference)
    weather_features = 0
    if weather is not None:
        indexed = weather.copy()
        indexed["DATE"] = pd.to_datetime(indexed["DATE"])
        indexed = indexed.set_index("DATE").sort_index()

        def raw_weather_features(dates: pd.DatetimeIndex) -> np.ndarray:
            selected_weather = indexed.reindex(dates)
            required = ["PRCP", "SNOW", "SNWD", "TMAX", "TMIN"]
            if selected_weather[required].isna().any().any():
                missing_dates = selected_weather.index[
                    selected_weather[required].isna().any(axis=1)
                ]
                raise ValueError(
                    f"weather observations are incomplete for {missing_dates.tolist()[:5]}"
                )
            temperature_mean = (
                selected_weather["TMAX"].to_numpy(np.float64)
                + selected_weather["TMIN"].to_numpy(np.float64)
            ) / 2.0
            temperature_range = (
                selected_weather["TMAX"].to_numpy(np.float64)
                - selected_weather["TMIN"].to_numpy(np.float64)
            )
            return np.column_stack(
                [
                    temperature_mean,
                    temperature_range,
                    np.log1p(selected_weather["PRCP"].to_numpy(np.float64)),
                    np.log1p(selected_weather["SNOW"].to_numpy(np.float64)),
                    np.log1p(selected_weather["SNWD"].to_numpy(np.float64)),
                ]
            )

        training_weather = raw_weather_features(training_dates)
        target_weather = raw_weather_features(target_dates)
        means = training_weather.mean(axis=0)
        scales = training_weather.std(axis=0)
        scales[scales <= 1e-12] = 1.0
        design = np.column_stack([design, (training_weather - means) / scales])
        target_design = np.column_stack([target_design, (target_weather - means) / scales])
        weather_features = training_weather.shape[1]
    tensor = sparse_training_tensor(daily, window, n_zones)
    graph = build_mobility_graph(tensor)
    laplacian = np.diag(graph.degree) - graph.adjacency
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    outcomes = np.moveaxis(training_cube, 2, 0)
    spectral_outcomes = np.einsum(
        "ia,tij,jb->tab", eigenvectors, outcomes, eigenvectors, optimize=True
    )
    cross = np.einsum("tp,tab->pab", design, spectral_outcomes, optimize=True)
    gram = design.T @ design
    base_penalty = ridge * np.eye(design.shape[1], dtype=np.float64)
    base_penalty[0, 0] = 0.0
    coefficients = np.zeros_like(cross)
    for left in range(n_zones):
        for right in range(n_zones):
            graph_penalty = spatial_alpha * (
                eigenvalues[left] + eigenvalues[right]
            )
            coefficients[:, left, right] = np.linalg.solve(
                gram
                + base_penalty
                + graph_penalty * np.eye(design.shape[1], dtype=np.float64),
                cross[:, left, right],
            )
    spectral_prediction = np.einsum(
        "tp,pab->tab", target_design, coefficients, optimize=True
    )
    raw_prediction = np.einsum(
        "ia,tab,jb->tij",
        eigenvectors,
        spectral_prediction,
        eigenvectors,
        optimize=True,
    )
    negative_fraction = float(np.mean(raw_prediction < 0))
    prediction = np.maximum(raw_prediction, 0.0)
    # L 1 = 0: the two-sided graph penalty preserves the sum before clipping.
    total_coefficients = np.linalg.solve(
        gram + base_penalty, design.T @ outcomes.sum(axis=(1, 2))
    )
    reference_daily_totals = target_design @ total_coefficients
    raw_daily_totals = raw_prediction.sum(axis=(1, 2))
    diagnostics = {
        "spatial_alpha": spatial_alpha,
        "ridge": ridge,
        "graph_edges": int(np.count_nonzero(np.triu(graph.adjacency, 1))),
        "graph_eigenvalue_min": float(eigenvalues.min()),
        "graph_eigenvalue_max": float(eigenvalues.max()),
        "raw_negative_prediction_fraction": negative_fraction,
        "raw_prediction_total": float(raw_prediction.sum()),
        "clipping_added_trips": float(-raw_prediction[raw_prediction < 0].sum()),
        "raw_total_invariance_max_abs_error": float(
            np.max(np.abs(raw_daily_totals - reference_daily_totals))
        ),
        "strictly_convex_from_ridge": bool(ridge > 0),
        "weather_features": weather_features,
    }
    return np.moveaxis(prediction, 0, 2), target_dates, diagnostics


def calibrate_daily_totals(
    spatial_prediction: np.ndarray, daily_total_prediction: np.ndarray
) -> np.ndarray:
    if spatial_prediction.shape != daily_total_prediction.shape:
        raise ValueError("spatial and daily-total predictions must have matching shapes")
    source_totals = spatial_prediction.sum(axis=(0, 1))
    target_totals = daily_total_prediction.sum(axis=(0, 1))
    result = spatial_prediction.copy()
    positive = source_totals > 0
    result[:, :, positive] *= (target_totals[positive] / source_totals[positive])[None, None, :]
    if np.any(~positive & (target_totals > 0)):
        n_cells = spatial_prediction.shape[0] * spatial_prediction.shape[1]
        result[:, :, ~positive] = target_totals[~positive][None, None, :] / n_cells
    return np.maximum(result, 0.0)


def convex_forecast_ensemble(
    first: np.ndarray, second: np.ndarray, first_weight: float
) -> np.ndarray:
    """Combine equal-shaped forecasts with a fixed convex weight."""
    if first.shape != second.shape:
        raise ValueError("ensemble forecasts must have matching shapes")
    if not 0.0 <= first_weight <= 1.0:
        raise ValueError("ensemble weight must be in [0, 1]")
    return first_weight * first + (1.0 - first_weight) * second


def poisson_deviance(actual: np.ndarray, predicted: np.ndarray) -> float:
    mu = np.maximum(predicted, 1e-10)
    positive = actual > 0
    terms = mu - actual
    terms = terms.copy()
    terms[positive] += actual[positive] * np.log(actual[positive] / mu[positive])
    return 2.0 * float(np.sum(terms))


def forecast_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    if actual.shape != predicted.shape:
        raise ValueError(f"shape mismatch: actual={actual.shape}, predicted={predicted.shape}")
    if not np.isfinite(predicted).all() or np.any(predicted < 0):
        raise ValueError("predictions must be finite and nonnegative")
    actual_total = float(actual.sum())
    predicted_total = float(predicted.sum())
    daily_actual = actual.sum(axis=(0, 1))
    daily_predicted = predicted.sum(axis=(0, 1))
    origin_actual = actual.sum(axis=1)
    origin_predicted = predicted.sum(axis=1)
    destination_actual = actual.sum(axis=0)
    destination_predicted = predicted.sum(axis=0)
    denominator = max(actual_total, 1e-10)
    daily_error = daily_predicted - daily_actual
    return {
        "actual_total": actual_total,
        "predicted_total": predicted_total,
        "total_error": predicted_total - actual_total,
        "total_percent_error": 100.0 * (predicted_total - actual_total) / denominator,
        "daily_mae": float(np.mean(np.abs(daily_error))),
        "daily_rmse": float(np.sqrt(np.mean(daily_error * daily_error))),
        "daily_wape": float(np.sum(np.abs(daily_error)) / denominator),
        "origin_wape": float(np.sum(np.abs(origin_predicted - origin_actual)) / denominator),
        "destination_wape": float(
            np.sum(np.abs(destination_predicted - destination_actual)) / denominator
        ),
        "od_wape": float(np.sum(np.abs(predicted - actual)) / denominator),
        "poisson_deviance_per_trip": poisson_deviance(actual, predicted) / denominator,
    }


def result_row(
    model_name: str,
    model_spec: str,
    model_family: str,
    window: BacktestWindow,
    config: ModelConfig | None,
    metrics: dict[str, float],
    zone_level: str,
    runtime_seconds: float,
    initial_loss: float = math.nan,
    final_loss: float = math.nan,
    graph_edges: int = 0,
) -> dict:
    row = {
        "model_name": model_name,
        "model_spec": model_spec,
        "model_family": model_family,
        "zone_level": int(zone_level),
        "target_month": window.target_label,
        "cutoff": window.cutoff,
        "training_start": window.training_start,
        "training_end_exclusive": window.training_end_exclusive,
        "target_start": window.target_start,
        "target_end_exclusive": window.target_end_exclusive,
        "uses_target_outcomes_for_training": False,
        "runtime_seconds": runtime_seconds,
        "initial_objective": initial_loss,
        "final_objective": final_loss,
        "objective_reduction_percent": (
            100.0 * (initial_loss - final_loss) / initial_loss
            if np.isfinite(initial_loss) and initial_loss > 0
            else math.nan
        ),
        "graph_edges": graph_edges,
    }
    if config is None:
        row.update(
            {
                "rank": 0,
                "spatial_alpha": 0.0,
                "temporal_alpha": 0.0,
                "train_days": int((window.cutoff - window.training_start).days),
                "seed": 0,
                "iterations": 0,
                "recency_half_life_days": 0.0,
            }
        )
    else:
        row.update(asdict(config))
    row.update(metrics)
    return row


def aggregate_summary(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    group_columns = [
        "model_name",
        "model_spec",
        "model_family",
        "zone_level",
        "rank",
        "spatial_alpha",
        "temporal_alpha",
        "train_days",
        "seed",
        "iterations",
        "recency_half_life_days",
    ]
    summary = (
        results.groupby(group_columns, dropna=False)
        .agg(
            folds=("target_month", "nunique"),
            mean_total_percent_error=("total_percent_error", "mean"),
            mean_absolute_total_percent_error=(
                "total_percent_error", lambda values: float(np.mean(np.abs(values)))
            ),
            median_absolute_total_percent_error=(
                "total_percent_error",
                lambda values: float(np.median(np.abs(values))),
            ),
            mean_daily_wape=("daily_wape", "mean"),
            mean_origin_wape=("origin_wape", "mean"),
            mean_destination_wape=("destination_wape", "mean"),
            mean_od_wape=("od_wape", "mean"),
            mean_poisson_deviance_per_trip=("poisson_deviance_per_trip", "mean"),
            mean_runtime_seconds=("runtime_seconds", "mean"),
            total_actual=("actual_total", "sum"),
            total_predicted=("predicted_total", "sum"),
        )
        .reset_index()
    )
    summary["absolute_aggregate_percent_bias"] = (
        (summary["total_predicted"] - summary["total_actual"]).abs()
        / summary["total_actual"]
    )
    return summary.sort_values(
        ["mean_daily_wape", "median_absolute_total_percent_error", "mean_od_wape"]
    ).reset_index(drop=True)


def configuration_summary(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    group_columns = [
        "model_spec",
        "model_family",
        "zone_level",
        "rank",
        "spatial_alpha",
        "temporal_alpha",
        "train_days",
        "iterations",
        "recency_half_life_days",
    ]
    summary = (
        results.groupby(group_columns, dropna=False)
        .agg(
            folds=("target_month", "nunique"),
            seeds=("seed", "nunique"),
            mean_total_percent_error=("total_percent_error", "mean"),
            mean_absolute_total_percent_error=(
                "total_percent_error", lambda values: float(np.mean(np.abs(values)))
            ),
            sd_total_percent_error=("total_percent_error", "std"),
            mean_daily_wape=("daily_wape", "mean"),
            sd_daily_wape=("daily_wape", "std"),
            mean_origin_wape=("origin_wape", "mean"),
            mean_destination_wape=("destination_wape", "mean"),
            mean_od_wape=("od_wape", "mean"),
            mean_poisson_deviance_per_trip=("poisson_deviance_per_trip", "mean"),
            mean_runtime_seconds=("runtime_seconds", "mean"),
        )
        .reset_index()
    )
    return summary.sort_values(
        ["mean_daily_wape", "mean_absolute_total_percent_error", "mean_od_wape"]
    ).reset_index(drop=True)


def checkpoint(results: list[dict], output_dir: Path) -> None:
    frame = pd.DataFrame(results)
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output_dir / "fold_results.csv.tmp"
    frame.to_csv(temporary, index=False)
    temporary.replace(output_dir / "fold_results.csv")
    aggregate_summary(frame).to_csv(output_dir / "model_summary.csv", index=False)
    configuration_summary(frame).to_csv(
        output_dir / "configuration_summary.csv", index=False
    )


def existing_result_keys(path: Path) -> tuple[list[dict], set[tuple]]:
    if not path.exists():
        return [], set()
    frame = pd.read_csv(path)
    if "model_spec" not in frame:
        frame["model_spec"] = frame["model_name"].str.replace(
            r"_seed\d+$", "", regex=True
        )
    rows = frame.to_dict("records")
    keys = {
        (
            str(row["model_name"]),
            str(row["target_month"]),
            int(row["train_days"]),
            int(row["seed"]),
            int(row["iterations"]),
        )
        for row in rows
    }
    return rows, keys


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    daily, n_zones = load_daily_data(args)
    targets = inclusive_months(args.target_start, args.target_end)
    configurations = [
        ModelConfig(rank, spatial, temporal, train_days, seed, args.iterations, args.recency_half_life_days)
        for train_days in args.train_days
        for rank in args.ranks
        for spatial in args.spatial_alphas
        for temporal in args.temporal_alphas
        for seed in args.seeds
    ]
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "n_zones": n_zones,
        "daily_cache_rows": len(daily),
        "daily_cache_min_date": daily["date"].min(),
        "daily_cache_max_date": daily["date"].max(),
        "planned_cp_fits": len(targets) * len(configurations),
    }
    (output_dir / "run_configuration.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )
    results, completed = existing_result_keys(output_dir / "fold_results.csv")
    runs = 0
    baseline_windows: set[tuple[str, int]] = set()
    for target in targets:
        for train_days in args.train_days:
            window = make_backtest_window(target, train_days, args.gap_days, args.horizon_days)
            actual, target_dates = dense_actual(
                daily, window.target_start, window.target_end_exclusive, n_zones
            )
            if len(target_dates) != args.horizon_days or actual.sum() <= 0:
                raise ValueError(f"target data incomplete for {target}")
            if args.include_baselines and (target, train_days) not in baseline_windows:
                baseline_windows.add((target, train_days))
                baseline_name = f"weekday_mean_w{train_days}"
                baseline_key = (baseline_name, target, train_days, 0, 0)
                if baseline_key not in completed:
                    started = time.perf_counter()
                    predicted, _ = weekday_mean_baseline(
                        daily, window, n_zones, args.recency_half_life_days
                    )
                    results.append(
                        result_row(
                            baseline_name,
                            baseline_name,
                            "weekday_mean",
                            window,
                            None,
                            forecast_metrics(actual, predicted),
                            args.zone_level,
                            time.perf_counter() - started,
                        )
                    )
                    completed.add(baseline_key)
                    checkpoint(results, output_dir)
                seasonal_name = f"seasonal_yoy_w{train_days}"
                seasonal_key = (seasonal_name, target, train_days, 0, 0)
                if seasonal_key not in completed:
                    started = time.perf_counter()
                    seasonal = seasonal_yoy_baseline(daily, window, n_zones)
                    if seasonal is not None:
                        predicted, _ = seasonal
                        results.append(
                            result_row(
                                seasonal_name,
                                seasonal_name,
                                "seasonal_yoy",
                                window,
                                None,
                                forecast_metrics(actual, predicted),
                                args.zone_level,
                                time.perf_counter() - started,
                            )
                        )
                        completed.add(seasonal_key)
                        checkpoint(results, output_dir)
                calendar_name = f"calendar_ridge_w{train_days}"
                calendar_key = (calendar_name, target, train_days, 0, 0)
                if calendar_key not in completed:
                    started = time.perf_counter()
                    predicted, _ = calendar_ridge_baseline(
                        daily, window, n_zones, ridge=args.calendar_ridge
                    )
                    results.append(
                        result_row(
                            calendar_name,
                            calendar_name,
                            "calendar_ridge",
                            window,
                            None,
                            forecast_metrics(actual, predicted),
                            args.zone_level,
                            time.perf_counter() - started,
                        )
                    )
                    completed.add(calendar_key)
                    checkpoint(results, output_dir)
            if args.baselines_only:
                continue
            calendar_for_calibration = None
            if args.include_calibrated_cp:
                calibration_window = make_backtest_window(
                    target,
                    args.calibration_train_days,
                    args.gap_days,
                    args.horizon_days,
                )
                calendar_for_calibration, _ = calendar_ridge_baseline(
                    daily, calibration_window, n_zones, ridge=args.calendar_ridge
                )
            for config in (item for item in configurations if item.train_days == train_days):
                key = (config.name, target, train_days, config.seed, config.iterations)
                calibrated_name = (
                    f"hiercal{args.calibration_train_days}_{config.name}"
                )
                calibrated_spec = (
                    f"hiercal{args.calibration_train_days}_{config.spec_name}"
                )
                calibrated_key = (
                    calibrated_name,
                    target,
                    train_days,
                    config.seed,
                    config.iterations,
                )
                needs_raw = key not in completed
                needs_calibrated = (
                    args.include_calibrated_cp and calibrated_key not in completed
                )
                if not needs_raw and not needs_calibrated:
                    continue
                tensor = sparse_training_tensor(daily, window, n_zones)
                fit = fit_graph_cp(tensor, config)
                predicted = predict_cp(
                    fit, tensor, target_dates, config.recency_half_life_days
                )
                reported_row = None
                if needs_raw:
                    row = result_row(
                        config.name,
                        config.spec_name,
                        "graph_cp",
                        window,
                        config,
                        forecast_metrics(actual, predicted),
                        args.zone_level,
                        fit.runtime_seconds,
                        initial_loss=fit.initial_loss,
                        final_loss=fit.final_loss,
                        graph_edges=fit.graph_edges,
                    )
                    results.append(row)
                    completed.add(key)
                    reported_row = row
                if needs_calibrated:
                    calibrated = calibrate_daily_totals(
                        predicted, calendar_for_calibration
                    )
                    calibrated_row = result_row(
                        calibrated_name,
                        calibrated_spec,
                        "hierarchical_graph_cp",
                        window,
                        config,
                        forecast_metrics(actual, calibrated),
                        args.zone_level,
                        fit.runtime_seconds,
                        initial_loss=fit.initial_loss,
                        final_loss=fit.final_loss,
                        graph_edges=fit.graph_edges,
                    )
                    results.append(calibrated_row)
                    completed.add(calibrated_key)
                    if reported_row is None:
                        reported_row = calibrated_row
                runs += 1
                print(
                    f"[{runs}/{len(targets) * len(configurations)}] {target} {config.name}: "
                    f"daily_WAPE={reported_row['daily_wape']:.4f}, "
                    f"total_error={reported_row['total_percent_error']:.2f}%",
                    flush=True,
                )
                if runs % args.checkpoint_every == 0:
                    checkpoint(results, output_dir)
                if args.max_runs is not None and runs >= args.max_runs:
                    checkpoint(results, output_dir)
                    return
    checkpoint(results, output_dir)


if __name__ == "__main__":
    main()
