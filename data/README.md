# Data directory

Raw NYC TLC trip records are intentionally excluded from Git. Download the
six yellow/green taxi files used by the current experiments with:

```bash
python scripts/download_tlc_data.py --output-dir data/raw
```

The downloader uses the official NYC TLC CloudFront endpoint, writes files
atomically, validates each Parquet file, and records sizes, row counts, and
SHA-256 hashes in `data/raw/manifest.json`.

The TLC notes that trip records are provider submissions and does not
guarantee their completeness or accuracy. See:
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
