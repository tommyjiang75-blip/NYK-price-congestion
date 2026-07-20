#!/usr/bin/env python3
"""Download and validate the NYC TLC files used by this repository."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq


BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
DEFAULT_MONTHS = ("2024-12", "2025-01", "2025-02")
DEFAULT_TAXI_TYPES = ("yellow", "green")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--start-month", help="First month in an inclusive YYYY-MM range.")
    parser.add_argument("--end-month", help="Last month in an inclusive YYYY-MM range.")
    parser.add_argument(
        "--taxi-types",
        nargs="+",
        choices=("yellow", "green"),
        default=list(DEFAULT_TAXI_TYPES),
    )
    parser.add_argument("--force", action="store_true", help="Replace valid existing files.")
    args = parser.parse_args()
    if bool(args.start_month) != bool(args.end_month):
        parser.error("--start-month and --end-month must be provided together")
    if args.months and args.start_month:
        parser.error("use either --months or --start-month/--end-month, not both")
    return args


def inclusive_month_range(start: str, end: str) -> list[str]:
    current = datetime.strptime(start, "%Y-%m")
    final = datetime.strptime(end, "%Y-%m")
    if current > final:
        raise ValueError("start month must not be after end month")
    result = []
    while current <= final:
        result.append(current.strftime("%Y-%m"))
        year = current.year + (1 if current.month == 12 else 0)
        month = 1 if current.month == 12 else current.month + 1
        current = current.replace(year=year, month=month)
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parquet_metadata(path: Path) -> dict[str, int | str]:
    metadata = pq.ParquetFile(path).metadata
    if metadata.num_rows <= 0:
        raise ValueError(f"Parquet file has no rows: {path}")
    return {
        "bytes": path.stat().st_size,
        "rows": metadata.num_rows,
        "row_groups": metadata.num_row_groups,
        "sha256": sha256(path),
    }


def download(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "tc-congestion/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    months = (
        inclusive_month_range(args.start_month, args.end_month)
        if args.start_month
        else (args.months or list(DEFAULT_MONTHS))
    )
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        files: dict[str, dict[str, int | str]] = existing.get("files", {})
    else:
        files = {}

    for taxi_type in args.taxi_types:
        for month in months:
            filename = f"{taxi_type}_tripdata_{month}.parquet"
            destination = output_dir / filename
            url = f"{BASE_URL}/{filename}"
            if args.force or not destination.exists():
                print(f"Downloading {url} -> {destination}", flush=True)
                download(url, destination)
            info = parquet_metadata(destination)
            files[filename] = {"url": url, **info}
            print(f"Validated {filename}: {info['rows']:,} rows", flush=True)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "NYC Taxi and Limousine Commission trip record data",
        "files": files,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
