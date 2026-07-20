#!/usr/bin/env python3
"""Download and safely extract the official TLC taxi-zone shapefile."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path


URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
REQUIRED_SUFFIXES = (".shp", ".shx", ".dbf", ".prj")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/spatial/taxi_zones"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive: zipfile.ZipFile, output_dir: Path) -> None:
    root = output_dir.resolve()
    for member in archive.infolist():
        destination = (output_dir / member.filename).resolve()
        if root not in destination.parents and destination != root:
            raise ValueError(f"unsafe path in archive: {member.filename}")
    archive.extractall(output_dir)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / "taxi_zones.zip"
    if args.force or not archive_path.exists():
        request = urllib.request.Request(URL, headers={"User-Agent": "tc-congestion/1.0"})
        temporary = archive_path.with_suffix(".zip.part")
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        temporary.replace(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        safe_extract(archive, output_dir)
    shapefiles = list(output_dir.rglob("*.shp"))
    if len(shapefiles) != 1:
        raise ValueError(f"expected one shapefile, found {shapefiles}")
    stem = shapefiles[0].with_suffix("")
    missing = [str(stem.with_suffix(suffix)) for suffix in REQUIRED_SUFFIXES if not stem.with_suffix(suffix).exists()]
    if missing:
        raise FileNotFoundError(f"incomplete shapefile: {missing}")
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "url": URL,
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": sha256(archive_path),
        "shapefile": str(shapefiles[0]),
        "components": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in sorted(shapefiles[0].parent.glob(f"{stem.name}.*"))
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
