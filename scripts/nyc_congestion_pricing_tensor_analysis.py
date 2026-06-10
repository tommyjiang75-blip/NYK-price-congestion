#!/usr/bin/env python3
"""
NYC congestion-pricing tensor analysis for yellow taxi trips.

Constructs monthly tensors:
    pickup TLC LocationID x dropoff TLC LocationID x pickup hour of day

Tensor entry:
    X(i, j, h) = number of taxi trips from pickup LocationID i to
                 dropoff LocationID j during pickup hour h.

Run:
    python nyc_congestion_pricing_tensor_analysis.py

Optional:
    python nyc_congestion_pricing_tensor_analysis.py --data-dir ~/Downloads
    python nyc_congestion_pricing_tensor_analysis.py --save-tensors

Outputs are written to:
    nyc_congestion_pricing_tensor_outputs/
"""

from __future__ import annotations

import argparse
import io
import os
import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache")
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MONTH_FILES = {
    "2024-12": "yellow_tripdata_2024-12.parquet",
    "2025-01": "yellow_tripdata_2025-01.parquet",
    "2025-02": "yellow_tripdata_2025-02.parquet",
}

REQUIRED_COLUMNS = [
    "tpep_pickup_datetime",
    "PULocationID",
    "DOLocationID",
]

# Official TLC LocationIDs include 1..265, with 264/265 representing unknown
# and outside-of-NYC categories in the taxi zone lookup.
LOCATION_IDS = np.arange(1, 266, dtype=np.int64)
LOCATION_ID_TO_INDEX = {int(location_id): int(location_id - 1) for location_id in LOCATION_IDS}
N_ZONES = len(LOCATION_IDS)
N_HOURS = 24

# TLC LocationIDs inside the MTA Congestion Relief Zone, from the prior
# official CRZ taxi-zone identification step.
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

BLOCK_COLORS = {
    "A": "#1f77b4",
    "B": "#ff7f0e",
    "C": "#2ca02c",
    "D": "#7f7f7f",
}

TLC_ZONE_LOOKUP_URL = (
    "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
)


@dataclass(frozen=True)
class MonthlyTensor:
    month: str
    tensor: np.ndarray
    grouped: pd.DataFrame
    cleaned_trips: pd.DataFrame
    raw_rows: int
    rows_after_cleaning: int
    rows_dropped: int


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Build monthly NYC taxi tensors and analyze CRZ tensor blocks."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing the yellow_tripdata parquet files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "nyc_congestion_pricing_tensor_outputs",
        help="Directory for CSV reports, figures, and optional tensor files.",
    )
    parser.add_argument(
        "--zone-lookup",
        type=Path,
        default=None,
        help="Optional local taxi_zone_lookup.csv path.",
    )
    parser.add_argument(
        "--save-tensors",
        action="store_true",
        help="Save dense monthly tensors as compressed .npz files.",
    )
    return parser.parse_args()


def candidate_data_dirs(data_dir: Path | None) -> list[Path]:
    script_dir = Path(__file__).resolve().parent
    candidates = []
    if data_dir is not None:
        candidates.append(data_dir.expanduser())
    candidates.extend(
        [
            script_dir,
            Path.cwd(),
            Path.home() / "Downloads",
        ]
    )

    deduped = []
    seen = set()
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            deduped.append(resolved)
    return deduped


def resolve_parquet_paths(data_dir: Path | None) -> dict[str, Path]:
    search_dirs = candidate_data_dirs(data_dir)
    paths = {}
    missing = []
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
        searched = "\n".join(f"  - {path}" for path in search_dirs)
        raise FileNotFoundError(
            "Missing required parquet files:\n"
            + "\n".join(f"  - {name}" for name in missing)
            + "\n\nSearched directories:\n"
            + searched
        )
    return paths


def load_zone_lookup(zone_lookup_path: Path | None, output_dir: Path) -> pd.DataFrame:
    if zone_lookup_path is not None:
        lookup = pd.read_csv(zone_lookup_path.expanduser())
    else:
        local_candidates = [
            Path(__file__).resolve().parent / "taxi_zone_lookup.csv",
            Path.cwd() / "taxi_zone_lookup.csv",
            output_dir / "taxi_zone_lookup.csv",
        ]
        local_file = next((path for path in local_candidates if path.exists()), None)
        if local_file is not None:
            lookup = pd.read_csv(local_file)
        else:
            csv_text = download_text(TLC_ZONE_LOOKUP_URL)
            lookup = pd.read_csv(io.StringIO(csv_text))
            output_dir.mkdir(parents=True, exist_ok=True)
            lookup.to_csv(output_dir / "taxi_zone_lookup.csv", index=False)

    required = {"LocationID", "Borough", "Zone", "service_zone"}
    missing = required - set(lookup.columns)
    if missing:
        raise ValueError(f"taxi zone lookup missing columns: {sorted(missing)}")

    lookup = lookup.copy()
    lookup["LocationID"] = lookup["LocationID"].astype(int)
    return lookup


def download_text(url: str) -> str:
    """Download text, with a fallback for older local Python certificate stores."""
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


def zone_name_map(lookup: pd.DataFrame) -> dict[int, str]:
    mapping = {}
    for row in lookup.itertuples(index=False):
        mapping[int(row.LocationID)] = f"{row.Zone} ({row.Borough})"
    return mapping


def require_parquet_engine() -> None:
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

    raise ImportError(
        "Reading parquet requires either pyarrow or fastparquet. Install one with:\n"
        "    python3 -m pip install pyarrow\n"
        "or:\n"
        "    python3 -m pip install fastparquet"
    )


def construct_monthly_tensor(month: str, parquet_path: Path) -> MonthlyTensor:
    df = pd.read_parquet(parquet_path, columns=REQUIRED_COLUMNS)
    raw_rows = len(df)

    clean = df.copy()
    clean["pickup_datetime"] = pd.to_datetime(
        clean["tpep_pickup_datetime"], errors="coerce"
    )
    clean["PULocationID"] = pd.to_numeric(clean["PULocationID"], errors="coerce")
    clean["DOLocationID"] = pd.to_numeric(clean["DOLocationID"], errors="coerce")
    clean = clean.dropna(subset=["pickup_datetime", "PULocationID", "DOLocationID"])

    month_start = pd.Period(month, freq="M").to_timestamp()
    next_month_start = month_start + pd.offsets.MonthBegin(1)
    clean = clean[
        (clean["pickup_datetime"] >= month_start)
        & (clean["pickup_datetime"] < next_month_start)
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

    tensor = np.zeros((N_ZONES, N_ZONES, N_HOURS), dtype=np.int64)
    if not grouped.empty:
        pickup_idx = grouped["PULocationID"].to_numpy(dtype=np.int64) - 1
        dropoff_idx = grouped["DOLocationID"].to_numpy(dtype=np.int64) - 1
        hour_idx = grouped["hour"].to_numpy(dtype=np.int64)
        tensor[pickup_idx, dropoff_idx, hour_idx] = grouped[
            "trip_count"
        ].to_numpy(dtype=np.int64)

    rows_after_cleaning = len(clean)
    rows_dropped = raw_rows - rows_after_cleaning
    return MonthlyTensor(
        month=month,
        tensor=tensor,
        grouped=grouped,
        cleaned_trips=clean[["PULocationID", "DOLocationID", "hour"]],
        raw_rows=raw_rows,
        rows_after_cleaning=rows_after_cleaning,
        rows_dropped=rows_dropped,
    )


def nonzero_distribution(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            "min": 0,
            "max": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "p25": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p99": 0.0,
        }

    return {
        "min": int(np.min(values)),
        "max": int(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p99": float(np.percentile(values, 99)),
    }


def monthly_tensor_summary(monthly: MonthlyTensor) -> dict[str, float | int | str]:
    tensor = monthly.tensor
    nonzero_values = tensor[tensor > 0]
    total_entries = int(tensor.size)
    nonzero_entries = int(nonzero_values.size)
    zero_entries = total_entries - nonzero_entries
    sparsity = 100.0 * zero_entries / total_entries
    density = 100.0 * nonzero_entries / total_entries

    pickup_totals = tensor.sum(axis=(1, 2))
    dropoff_totals = tensor.sum(axis=(0, 2))
    hourly_totals = tensor.sum(axis=(0, 1))

    summary = {
        "month": monthly.month,
        "tensor_shape": str(tensor.shape),
        "pickup_axis_size": tensor.shape[0],
        "dropoff_axis_size": tensor.shape[1],
        "hour_axis_size": tensor.shape[2],
        "total_entries": total_entries,
        "nonzero_entries": nonzero_entries,
        "zero_entries": zero_entries,
        "sparsity_pct": sparsity,
        "density_pct": density,
        "total_trips": int(tensor.sum()),
        "active_pickup_zones": int(np.count_nonzero(pickup_totals)),
        "active_dropoff_zones": int(np.count_nonzero(dropoff_totals)),
        "active_hours": int(np.count_nonzero(hourly_totals)),
        "raw_rows": monthly.raw_rows,
        "rows_after_cleaning": monthly.rows_after_cleaning,
        "rows_dropped": monthly.rows_dropped,
    }
    summary.update({f"nonzero_{k}": v for k, v in nonzero_distribution(nonzero_values).items()})
    return summary


def add_block_column(grouped: pd.DataFrame) -> pd.DataFrame:
    classified = grouped.copy()
    pickup_inside = classified["PULocationID"].isin(CRZ_LOCATION_SET)
    dropoff_inside = classified["DOLocationID"].isin(CRZ_LOCATION_SET)

    classified["block"] = np.select(
        [
            pickup_inside & dropoff_inside,
            ~pickup_inside & dropoff_inside,
            pickup_inside & ~dropoff_inside,
            ~pickup_inside & ~dropoff_inside,
        ],
        ["A", "B", "C", "D"],
        default="D",
    )
    return classified


def block_total_entries(block_name: str) -> int:
    block = BLOCKS[block_name]
    return int(len(block["pickup_ids"]) * len(block["dropoff_ids"]) * N_HOURS)


def analyze_blocks(monthly: MonthlyTensor) -> tuple[pd.DataFrame, pd.DataFrame]:
    classified = add_block_column(monthly.grouped)
    rows = []
    hourly_rows = []

    for block_name, block_info in BLOCKS.items():
        block_data = classified[classified["block"] == block_name]
        nonzero_values = block_data["trip_count"].to_numpy(dtype=np.int64)
        total_entries = block_total_entries(block_name)
        nonzero_entries = int(len(block_data))
        zero_entries = total_entries - nonzero_entries
        total_trips = int(nonzero_values.sum()) if nonzero_entries else 0

        dist = nonzero_distribution(nonzero_values)
        rows.append(
            {
                "month": monthly.month,
                "block": block_name,
                "block_label": block_info["label"],
                "pickup_zones": len(block_info["pickup_ids"]),
                "dropoff_zones": len(block_info["dropoff_ids"]),
                "total_entries": total_entries,
                "total_trips": total_trips,
                "nonzero_entries": nonzero_entries,
                "zero_entries": zero_entries,
                "sparsity_pct": 100.0 * zero_entries / total_entries,
                "density_pct": 100.0 * nonzero_entries / total_entries,
                "mean_all_entries": total_trips / total_entries,
                "mean_nonzero_entries": dist["mean"],
                "median_nonzero_entries": dist["median"],
                "std_nonzero_entries": dist["std"],
                "p25_nonzero_entries": dist["p25"],
                "p75_nonzero_entries": dist["p75"],
                "p90_nonzero_entries": dist["p90"],
                "p99_nonzero_entries": dist["p99"],
                "min_nonzero_entries": dist["min"],
                "max_nonzero_entries": dist["max"],
            }
        )

        hourly_totals = (
            block_data.groupby("hour", observed=True)["trip_count"].sum().reindex(range(24), fill_value=0)
        )
        for hour, trip_count in hourly_totals.items():
            hourly_rows.append(
                {
                    "month": monthly.month,
                    "block": block_name,
                    "block_label": block_info["label"],
                    "hour": int(hour),
                    "trip_count": int(trip_count),
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(hourly_rows)


def top_zones(monthly: MonthlyTensor, axis: str, name_lookup: dict[int, str]) -> pd.DataFrame:
    if axis not in {"pickup", "dropoff"}:
        raise ValueError("axis must be 'pickup' or 'dropoff'")

    if axis == "pickup":
        totals = monthly.tensor.sum(axis=(1, 2))
        column = "PULocationID"
    else:
        totals = monthly.tensor.sum(axis=(0, 2))
        column = "DOLocationID"

    top_idx = np.argsort(totals)[::-1][:20]
    rows = []
    for rank, idx in enumerate(top_idx, start=1):
        location_id = int(idx + 1)
        rows.append(
            {
                "month": monthly.month,
                "rank": rank,
                column: location_id,
                "zone_name": name_lookup.get(location_id, f"LocationID {location_id}"),
                "total_trips": int(totals[idx]),
                "inside_crz": location_id in CRZ_LOCATION_SET,
            }
        )
    return pd.DataFrame(rows)


def write_crz_zone_table(lookup: pd.DataFrame, output_dir: Path) -> None:
    crz = lookup[lookup["LocationID"].isin(CRZ_LOCATION_SET)].copy()
    crz = crz.sort_values("LocationID")
    crz.to_csv(output_dir / "crz_taxi_zones.csv", index=False)


def save_tensor_if_requested(monthly: MonthlyTensor, output_dir: Path, enabled: bool) -> None:
    if not enabled:
        return
    np.savez_compressed(
        output_dir / f"tensor_{monthly.month}.npz",
        tensor=monthly.tensor,
        location_ids=LOCATION_IDS,
        hours=np.arange(N_HOURS, dtype=np.int64),
        crz_location_ids=CRZ_LOCATION_IDS,
    )


def format_int(value: float | int) -> str:
    return f"{int(value):,}"


def plot_hourly_blocks(block_hourly: pd.DataFrame, output_dir: Path) -> None:
    months = list(MONTH_FILES.keys())
    fig, axes = plt.subplots(len(months), 1, figsize=(11, 10), sharex=True)
    if len(months) == 1:
        axes = [axes]

    for ax, month in zip(axes, months):
        month_data = block_hourly[block_hourly["month"] == month]
        for block_name in BLOCKS:
            block_data = month_data[month_data["block"] == block_name].sort_values("hour")
            ax.plot(
                block_data["hour"],
                block_data["trip_count"],
                marker="o",
                linewidth=2,
                label=f"{block_name}: {BLOCKS[block_name]['label']}",
                color=BLOCK_COLORS[block_name],
            )
        ax.set_title(f"{month}: Hourly Trip Counts by CRZ Tensor Block")
        ax.set_ylabel("Trips")
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=2, fontsize=9)

    axes[-1].set_xlabel("Pickup hour of day")
    axes[-1].set_xticks(range(24))
    fig.tight_layout()
    fig.savefig(output_dir / "figure_1_hourly_block_trip_counts.png", dpi=180)
    plt.close(fig)


def plot_nonzero_histograms(
    monthly_results: Iterable[MonthlyTensor], output_dir: Path, log_scale: bool
) -> None:
    monthly_results = list(monthly_results)
    fig, axes = plt.subplots(1, len(monthly_results), figsize=(16, 4.8), sharey=log_scale)
    if len(monthly_results) == 1:
        axes = [axes]

    for ax, monthly in zip(axes, monthly_results):
        values = monthly.tensor[monthly.tensor > 0]
        if values.size:
            bins = min(120, max(20, int(np.sqrt(values.size))))
            ax.hist(values, bins=bins, color="#2f6f9f", edgecolor="white", linewidth=0.3)
        if log_scale:
            ax.set_yscale("log")
        ax.set_title(monthly.month)
        ax.set_xlabel("Nonzero tensor value")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Number of tensor entries" + (" (log scale)" if log_scale else ""))
    title = "Log-Scale Histogram of Nonzero Tensor Values" if log_scale else "Histogram of Nonzero Tensor Values"
    fig.suptitle(title, y=1.03, fontsize=14)
    fig.tight_layout()
    filename = (
        "figure_3_log_scale_nonzero_histogram.png"
        if log_scale
        else "figure_2_nonzero_histogram.png"
    )
    fig.savefig(output_dir / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_block_contributions(block_summary: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    months = list(MONTH_FILES.keys())
    block_names = list(BLOCKS.keys())
    x = np.arange(len(months))
    width = 0.18

    for idx, block_name in enumerate(block_names):
        values = []
        for month in months:
            total = block_summary[
                (block_summary["month"] == month) & (block_summary["block"] == block_name)
            ]["total_trips"].iloc[0]
            values.append(total)
        ax.bar(
            x + (idx - 1.5) * width,
            values,
            width=width,
            label=f"{block_name}: {BLOCKS[block_name]['label']}",
            color=BLOCK_COLORS[block_name],
        )

    ax.set_title("Block Contribution Comparison")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total trips")
    ax.set_xticks(x)
    ax.set_xticklabels(months)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "figure_4_block_contribution_comparison.png", dpi=180)
    plt.close(fig)


def plot_top_zones(top_df: pd.DataFrame, id_column: str, title: str, filename: str, output_dir: Path) -> None:
    months = list(MONTH_FILES.keys())
    fig, axes = plt.subplots(1, len(months), figsize=(18, 7), sharex=False)
    if len(months) == 1:
        axes = [axes]

    for ax, month in zip(axes, months):
        data = top_df[top_df["month"] == month].sort_values("rank", ascending=False)
        labels = [
            f"{int(row[id_column])}: {row['zone_name']}" for _, row in data.iterrows()
        ]
        colors = ["#1f77b4" if inside else "#8c8c8c" for inside in data["inside_crz"]]
        ax.barh(labels, data["total_trips"], color=colors)
        ax.set_title(month)
        ax.set_xlabel("Trips")
        ax.grid(True, axis="x", alpha=0.25)
        ax.tick_params(axis="y", labelsize=8)

    fig.suptitle(title, y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def summarize_answer(
    tensor_summary: pd.DataFrame,
    block_summary: pd.DataFrame,
    output_dir: Path,
) -> str:
    overall_block = (
        block_summary.groupby(["block", "block_label"], as_index=False)
        .agg(
            total_trips=("total_trips", "sum"),
            nonzero_entries=("nonzero_entries", "sum"),
            total_entries=("total_entries", "sum"),
            mean_nonzero_entries=("mean_nonzero_entries", "mean"),
            median_nonzero_entries=("median_nonzero_entries", "median"),
            p90_nonzero_entries=("p90_nonzero_entries", "mean"),
            p99_nonzero_entries=("p99_nonzero_entries", "mean"),
        )
        .sort_values("block")
    )
    overall_block["sparsity_pct"] = (
        100.0
        * (overall_block["total_entries"] - overall_block["nonzero_entries"])
        / overall_block["total_entries"]
    )

    most_traffic = overall_block.sort_values("total_trips", ascending=False).iloc[0]
    sparsest = overall_block.sort_values("sparsity_pct", ascending=False).iloc[0]

    lines = []
    lines.append("NYC congestion pricing tensor analysis summary")
    lines.append("")
    lines.append("1. Which tensor block contains the most traffic?")
    lines.append(
        f"   Overall, block {most_traffic['block']} ({most_traffic['block_label']}) "
        f"contains the most traffic: {format_int(most_traffic['total_trips'])} trips "
        "across the analyzed months."
    )
    lines.append("")

    lines.append("2. Which tensor block is the sparsest?")
    lines.append(
        f"   Overall, block {sparsest['block']} ({sparsest['block_label']}) "
        f"is the sparsest: {sparsest['sparsity_pct']:.2f}% zero entries."
    )
    lines.append("")

    lines.append("3. How does the distribution of nonzero values differ across A, B, C, and D?")
    for row in overall_block.itertuples(index=False):
        lines.append(
            f"   Block {row.block} ({row.block_label}): "
            f"mean nonzero count {row.mean_nonzero_entries:.2f}, "
            f"median nonzero count {row.median_nonzero_entries:.2f}, "
            f"average p90 {row.p90_nonzero_entries:.2f}, "
            f"average p99 {row.p99_nonzero_entries:.2f}."
        )
    lines.append("")

    lines.append("4. Which tensor blocks appear most likely to be affected by congestion pricing?")
    lines.append(
        "   Blocks A, B, and C are directly CRZ-exposed because at least one endpoint "
        "is inside the Congestion Relief Zone. B and C capture cross-boundary demand "
        "between the CRZ and non-CRZ zones. A captures within-zone trips. D is the "
        "least directly exposed by endpoint classification, although some D trips may "
        "pass through the CRZ and cannot be identified from pickup/dropoff IDs alone."
    )
    lines.append("")

    lines.append("5. Most important observations before before-vs-after comparison:")
    for row in tensor_summary.itertuples(index=False):
        lines.append(
            f"   {row.month}: tensor shape {row.tensor_shape}, "
            f"{format_int(row.total_trips)} valid trips, "
            f"{row.sparsity_pct:.2f}% sparse, "
            f"{row.active_pickup_zones} active pickup zones, "
            f"{row.active_dropoff_zones} active dropoff zones, "
            f"{row.active_hours} active hours."
        )
    lines.append(
        "   The block sizes are highly unequal: D has far more possible entries than "
        "A, B, or C because most TLC LocationIDs are outside S. Compare both total "
        "trips and density/sparsity, not total trips alone."
    )

    text = "\n".join(lines) + "\n"
    (output_dir / "analysis_summary.txt").write_text(text, encoding="utf-8")
    return text


def print_table(title: str, df: pd.DataFrame, columns: list[str]) -> None:
    print("\n" + title)
    print(df[columns].to_string(index=False))


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    require_parquet_engine()
    parquet_paths = resolve_parquet_paths(args.data_dir)
    lookup = load_zone_lookup(args.zone_lookup, output_dir)
    names = zone_name_map(lookup)
    write_crz_zone_table(lookup, output_dir)

    monthly_results = []
    for month, parquet_path in parquet_paths.items():
        print(f"Loading {month}: {parquet_path}")
        monthly = construct_monthly_tensor(month, parquet_path)
        monthly_results.append(monthly)
        save_tensor_if_requested(monthly, output_dir, args.save_tensors)

    tensor_summary = pd.DataFrame(
        [monthly_tensor_summary(monthly) for monthly in monthly_results]
    )
    block_frames = []
    hourly_frames = []
    pickup_top_frames = []
    dropoff_top_frames = []

    for monthly in monthly_results:
        block_summary, block_hourly = analyze_blocks(monthly)
        block_frames.append(block_summary)
        hourly_frames.append(block_hourly)
        pickup_top_frames.append(top_zones(monthly, "pickup", names))
        dropoff_top_frames.append(top_zones(monthly, "dropoff", names))

    block_summary = pd.concat(block_frames, ignore_index=True)
    block_hourly = pd.concat(hourly_frames, ignore_index=True)
    top_pickups = pd.concat(pickup_top_frames, ignore_index=True)
    top_dropoffs = pd.concat(dropoff_top_frames, ignore_index=True)

    tensor_summary.to_csv(output_dir / "monthly_tensor_summary.csv", index=False)
    block_summary.to_csv(output_dir / "monthly_block_summary.csv", index=False)
    block_hourly.to_csv(output_dir / "monthly_block_hourly_totals.csv", index=False)
    top_pickups.to_csv(output_dir / "top20_pickup_zones.csv", index=False)
    top_dropoffs.to_csv(output_dir / "top20_dropoff_zones.csv", index=False)

    plot_hourly_blocks(block_hourly, output_dir)
    plot_nonzero_histograms(monthly_results, output_dir, log_scale=False)
    plot_nonzero_histograms(monthly_results, output_dir, log_scale=True)
    plot_block_contributions(block_summary, output_dir)
    plot_top_zones(
        top_pickups,
        "PULocationID",
        "Top 20 Pickup Zones by Total Trips",
        "figure_5_top20_pickup_zones.png",
        output_dir,
    )
    plot_top_zones(
        top_dropoffs,
        "DOLocationID",
        "Top 20 Dropoff Zones by Total Trips",
        "figure_6_top20_dropoff_zones.png",
        output_dir,
    )

    summary_text = summarize_answer(tensor_summary, block_summary, output_dir)

    print_table(
        "Monthly tensor summary",
        tensor_summary,
        [
            "month",
            "tensor_shape",
            "total_entries",
            "nonzero_entries",
            "zero_entries",
            "sparsity_pct",
            "density_pct",
            "total_trips",
            "active_pickup_zones",
            "active_dropoff_zones",
            "active_hours",
        ],
    )
    print_table(
        "Monthly block summary",
        block_summary,
        [
            "month",
            "block",
            "block_label",
            "total_trips",
            "nonzero_entries",
            "sparsity_pct",
            "mean_nonzero_entries",
            "median_nonzero_entries",
        ],
    )
    print("\n" + summary_text)
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
