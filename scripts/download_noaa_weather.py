#!/usr/bin/env python3
"""Download NOAA GHCN-Daily observations for Central Park (USW00094728)."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


URL = (
    "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/"
    "access/USW00094728.csv"
)
REQUIRED_COLUMNS = {"DATE", "PRCP", "SNOW", "SNWD", "TMAX", "TMIN"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("data/weather/central_park_ghcn_daily.csv")
    )
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2025-02-28")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    source = output.with_name("central_park_ghcn_daily_full.csv")
    request = urllib.request.Request(URL, headers={"User-Agent": "tc-congestion/1.0"})
    temporary = source.with_suffix(".csv.part")
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
    temporary.replace(source)
    raw = pd.read_csv(source, low_memory=False)
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"NOAA file is missing columns: {sorted(missing)}")
    raw["DATE"] = pd.to_datetime(raw["DATE"])
    selected = raw[
        raw["DATE"].between(pd.Timestamp(args.start), pd.Timestamp(args.end))
    ][["STATION", "NAME", "DATE", "PRCP", "SNOW", "SNWD", "TMAX", "TMIN"]].copy()
    expected_dates = pd.date_range(args.start, args.end, freq="D")
    if set(selected["DATE"]) != set(expected_dates):
        missing_dates = expected_dates.difference(selected["DATE"])
        raise ValueError(f"NOAA series is incomplete: {missing_dates.tolist()[:10]}")
    selected.to_csv(output, index=False)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "url": URL,
        "station": "USW00094728",
        "start": args.start,
        "end": args.end,
        "rows": len(selected),
        "missing_values": selected.isna().sum().to_dict(),
        "source_sha256": sha256(source),
        "subset_sha256": sha256(output),
        "units": "GHCN-Daily native units; features are standardized within each training fold",
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
