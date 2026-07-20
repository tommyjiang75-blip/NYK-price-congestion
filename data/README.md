# Data directory

Raw NYC TLC trip records are intentionally excluded from Git. Download the
yellow-taxi history used by the publication pipeline with:

```bash
python scripts/download_tlc_data.py --output-dir data/raw \
  --taxi-types yellow --start-month 2021-01 --end-month 2025-02
```

The downloader uses the official NYC TLC CloudFront endpoint, writes files
atomically, validates each Parquet file, and records sizes, row counts, and
SHA-256 hashes in `data/raw/manifest.json`.

The rolling scripts construct ignored daily caches under `data/processed/`.
The standard 20-zone and 265-zone caches cover 2022--2025; the seasonal--graph
tuning cache begins in 2021 so its 2023 folds can use both a 364-day lag and a
strictly pre-cutoff scaling window.

Download the official TLC taxi-zone polygons and Central Park GHCN-Daily
weather sensitivity data with:

```bash
python scripts/download_taxi_zones.py
python scripts/download_noaa_weather.py
```

Their source manifests are written beside the ignored data under
`data/spatial/` and `data/weather/`. Realized weather is used only for the
explicitly labeled retrospective conditional sensitivity.

The TLC notes that trip records are provider submissions and does not
guarantee their completeness or accuracy. See:
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
