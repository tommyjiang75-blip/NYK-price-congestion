#!/usr/bin/env python3
"""Relate frozen OD forecasts to a fixed 2024 subway-entrance geography.

This is a descriptive extension after the original forecasting benchmark.
Coverage definitions are fixed independently of the policy-period outcomes.
All trips remain in the all-trip analysis; airports/unknowns form a separate
class. A second normalization explicitly conditions on non-airport/other OD.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile
from pyproj import Transformer
from shapely import make_valid
from shapely.geometry import Point, shape
from shapely.ops import transform, unary_union

import rolling_tensor_backtest as rolling

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/audited_transit_coverage"
SOURCE = ROOT / "data/spatial/subway_entrances_2024"
SOURCE_URL = "https://data.ny.gov/api/views/i9wp-a4ja/rows.csv?accessType=DOWNLOAD"
METADATA_URL = "https://data.ny.gov/api/views/i9wp-a4ja.json"
OVERVIEW_URL = (
    "https://data.ny.gov/api/views/i9wp-a4ja/files/"
    "0ec286d8-636f-43a0-89b1-ffa0b1695047?download=true"
)
RADII = (400, 800, 1200)
PRIMARY_RADIUS = 800
COVERAGE_THRESHOLD = 0.5
SPECIAL_GROUPS = (15, 20)
TARGETS = rolling.inclusive_months("2024-02", "2024-12") + ["2025-02"]
CLASS_NAMES = ("higher_to_higher", "higher_to_lower", "lower_to_higher",
               "lower_to_lower", "airport_or_other_endpoint")
MODEL_NAMES = ("balanced_ensemble", "annual_seasonal", "calendar_ridge")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_sources() -> dict:
    SOURCE.mkdir(parents=True, exist_ok=True)
    files = {"entrances.csv": SOURCE_URL, "metadata.json": METADATA_URL,
             "overview.pdf": OVERVIEW_URL}
    manifest_path = SOURCE / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for name, item in manifest["files"].items():
            if not (SOURCE / name).exists() or sha256(SOURCE / name) != item["sha256"]:
                raise ValueError(f"cached source changed: {name}")
        return manifest
    records = {}
    for name, url in files.items():
        request = urllib.request.Request(url, headers={"User-Agent": "tc-congestion/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
        (SOURCE / name).write_bytes(payload)
        records[name] = {"url": url, "bytes": len(payload), "sha256": sha256(SOURCE / name)}
    manifest = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "geography_reference": "August 2024; see MTA overview",
        "later_route_changes_used": False,
        "files": records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def coverage_class(coverage: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """0=higher coverage, 1=lower coverage, 2=airport/other."""
    coverage = np.asarray(coverage, dtype=float)
    group_ids = np.asarray(group_ids)
    if coverage.shape != group_ids.shape or not np.isfinite(coverage).all():
        raise ValueError("coverage and group IDs must match and be finite")
    if np.any(coverage < 0) or np.any(coverage > 1):
        raise ValueError("coverage must lie in [0, 1]")
    classes = np.where(coverage >= COVERAGE_THRESHOLD, 0, 1)
    classes[np.isin(group_ids, SPECIAL_GROUPS)] = 2
    return classes


def pair_class_ids(classes: np.ndarray) -> np.ndarray:
    classes = np.asarray(classes)
    if classes.ndim != 1 or not np.isin(classes, [0, 1, 2]).all():
        raise ValueError("expected 1D endpoint classes 0, 1, 2")
    result = classes[:, None] * 2 + classes[None, :]
    result[(classes[:, None] == 2) | (classes[None, :] == 2)] = 4
    return result


def summarize_shares(actual: np.ndarray, predicted: np.ndarray,
                     classes: np.ndarray, exclude_special: bool = False) -> list[dict]:
    """Shares use monthly totals, never rescale or refit the underlying forecast."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.shape != (len(classes), len(classes)):
        raise ValueError("expected square monthly OD matrices matching classes")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("nonfinite input")
    if (actual < 0).any() or (predicted < 0).any():
        raise ValueError("negative input")
    labels = pair_class_ids(classes)
    keep = labels < 4 if exclude_special else np.ones_like(labels, dtype=bool)
    actual_total, predicted_total = actual[keep].sum(), predicted[keep].sum()
    if actual_total <= 0 or predicted_total <= 0:
        raise ValueError("normalization requires positive totals")
    rows = []
    for index in range(4 if exclude_special else 5):
        selected = labels == index
        observed = float(actual[selected].sum())
        forecast = float(predicted[selected].sum())
        rows.append({
            "flow_class": CLASS_NAMES[index], "actual": observed, "predicted": forecast,
            "actual_denominator": float(actual_total),
            "predicted_denominator": float(predicted_total),
            "actual_share_percent": 100 * observed / actual_total,
            "predicted_share_percent": 100 * forecast / predicted_total,
            "share_gap_pp": 100 * (observed / actual_total - forecast / predicted_total),
        })
    np.testing.assert_allclose(sum(row["share_gap_pp"] for row in rows), 0, atol=1e-10)
    return rows


def geography() -> tuple[pd.DataFrame, dict]:
    entrances = pd.read_csv(SOURCE / "entrances.csv")
    entrances.columns = entrances.columns.str.lower().str.replace(" ", "_")
    permitted = entrances["entry_allowed"].str.upper().eq("YES")
    subway = entrances["division"].ne("SIR")
    selected = entrances.loc[permitted & subway, ["entrance_longitude", "entrance_latitude"]]
    if selected.isna().any().any():
        raise ValueError("missing coordinates in usable entrances")
    unique = selected.drop_duplicates()
    lon, lat = unique["entrance_longitude"], unique["entrance_latitude"]
    if not (lon.between(-75, -73).all() and lat.between(40, 42).all()):
        raise ValueError("entrance coordinates outside NYC bounds")
    to_meters = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True)
    x, y = to_meters.transform(lon.to_numpy(), lat.to_numpy())
    points = [Point(a, b) for a, b in zip(x, y)]
    zone_path = ROOT / "data/spatial/taxi_zones/taxi_zones/taxi_zones.shp"
    zone_transform = Transformer.from_crs(
        zone_path.with_suffix(".prj").read_text(), "EPSG:32618", always_xy=True
    )
    mapping = pd.read_csv(rolling.DEFAULT_MAPPING)
    id_to_group = mapping.set_index("LocationID")["aggregated_group_id"].to_dict()
    polygons: dict[int, list] = {i: [] for i in range(1, 21)}
    repaired = 0
    represented_ids = set()
    for record in shapefile.Reader(str(zone_path)).iterShapeRecords():
        zone_id = int(record.record.as_dict()["LocationID"])
        geom = shape(record.shape.__geo_interface__)
        if not geom.is_valid:
            geom = make_valid(geom)
            repaired += 1
        polygons[id_to_group[zone_id]].append(transform(zone_transform.transform, geom))
        represented_ids.add(zone_id)
    group_geometries = {i: unary_union(parts) for i, parts in polygons.items()}
    if any(g.is_empty for g in group_geometries.values()):
        raise ValueError("a group has no spatial geometry")
    names = mapping.drop_duplicates("aggregated_group_id").set_index("aggregated_group_id")
    rows = []
    for radius in RADII:
        catchment = unary_union([p.buffer(radius, quad_segs=16) for p in points])
        for group_id, geom in group_geometries.items():
            fraction = min(1.0, max(0.0, geom.intersection(catchment).area / geom.area))
            label = int(coverage_class(np.array([fraction]), np.array([group_id]))[0])
            rows.append({
                "radius_m": radius, "group_id": group_id,
                "group_name": names.loc[group_id, "aggregated_group_name"],
                "area_km2": geom.area / 1e6, "covered_area_fraction": fraction,
                "coverage_class_id": label,
                "coverage_class": ("higher", "lower", "airport_or_other")[label],
            })
    audit = {
        "source_rows": len(entrances), "sir_rows": int((~subway).sum()),
        "non_entry_subway_rows": int((subway & ~permitted).sum()),
        "usable_subway_entry_rows": len(selected), "unique_entry_points": len(unique),
        "duplicate_coordinates_merged": len(selected) - len(unique),
        "zone_shapes_repaired": repaired,
        "locations_without_geometry": sorted(set(id_to_group) - represented_ids),
        "area_projection": "EPSG:32618", "buffer_quad_segs": 16,
        "shapefile_component_sha256": {
            suffix: sha256(zone_path.with_suffix(suffix))
            for suffix in (".shp", ".shx", ".dbf", ".prj")
        },
        "coverage_is_area_not_population_or_trip_weighted": True,
        "straight_line_distance_not_walking_network_distance": True,
        "fixed_august_2024_geography_used_for_all_historical_annotations": True,
    }
    return pd.DataFrame(rows), audit


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Save the analysis choices before loading outcome data.
    design = {
        "primary_radius_m": PRIMARY_RADIUS, "sensitivity_radii_m": list(RADII),
        "higher_coverage_area_threshold": COVERAGE_THRESHOLD,
        "airport_or_other_groups": list(SPECIAL_GROUPS), "targets": TARGETS,
        "models": list(MODEL_NAMES), "forecast_hyperparameters_retuned": False,
        "analysis_extension_after_original_benchmark": True,
        "group_thresholds_not_selected_on_outcomes": True,
        "primary_model": "balanced_ensemble", "historical_reference_months": 11,
        "formal_causal_or_significance_test": None,
    }
    (OUTPUT / "analysis_design.json").write_text(json.dumps(design, indent=2) + "\n")
    source_manifest = download_sources()
    coverage, geo_audit = geography()
    coverage.to_csv(OUTPUT / "group_coverage.csv", index=False)
    daily_path = ROOT / "data/processed/daily_od_20zone_2021_2025.parquet"
    daily = pd.read_parquet(daily_path)
    daily["date"] = pd.to_datetime(daily["date"])
    archived = pd.read_csv(ROOT / "outputs/audited_forecast_structure/fold_error_components.csv")
    all_rows, od_rows = [], []
    for target in TARGETS:
        window = rolling.make_backtest_window(target, 365)
        actual, _ = rolling.dense_actual(daily, window.target_start, window.target_end_exclusive, 20)
        seasonal, _ = rolling.seasonal_yoy_baseline(daily, window, 20)
        regularized, _, _ = rolling.graph_calendar_ridge_baseline(daily, window, 20, 0.1)
        calendar, _, _ = rolling.graph_calendar_ridge_baseline(daily, window, 20, 0)
        forecasts = {
            "balanced_ensemble": rolling.convex_forecast_ensemble(seasonal, regularized, 0.3),
            "annual_seasonal": seasonal, "calendar_ridge": calendar,
        }
        actual_month = actual.sum(axis=2)
        reference = archived[(archived["target_month"] == target) &
                             (archived["model_spec"] == "seasonal_graph_s0.1_q0.3_w365")].iloc[0]
        metrics = rolling.forecast_metrics(actual, forecasts["balanced_ensemble"])
        for metric in ("actual_total", "predicted_total", "od_wape", "daily_wape"):
            np.testing.assert_allclose(metrics[metric], reference[metric], atol=1e-6, rtol=1e-9)
        for model, prediction in forecasts.items():
            predicted_month = prediction.sum(axis=2)
            for radius, group in coverage.groupby("radius_m"):
                classes = group.sort_values("group_id")["coverage_class_id"].to_numpy()
                for exclude_special in (False, True):
                    base = {
                        "target_month": target, "model": model, "radius_m": radius,
                        "universe": "non_airport_other" if exclude_special else "all_trips",
                        "cutoff": str(window.cutoff.date()),
                        "uses_target_outcomes_for_training": False,
                    }
                    all_rows.extend({**base, **row} for row in
                                    summarize_shares(actual_month, predicted_month, classes, exclude_special))
            if model == "balanced_ensemble":
                for i in range(20):
                    for j in range(20):
                        od_rows.append({
                            "target_month": target, "origin_group": i + 1, "destination_group": j + 1,
                            "actual": actual_month[i, j], "predicted": predicted_month[i, j],
                            "share_gap_pp": 100 * (actual_month[i, j] / actual_month.sum() -
                                                   predicted_month[i, j] / predicted_month.sum()),
                        })
        print(f"Completed {target}", flush=True)
    frame = pd.DataFrame(all_rows)
    summaries = []
    for key, block in frame.groupby(["model", "radius_m", "universe", "flow_class"]):
        history = block[block.target_month.ne("2025-02")]["share_gap_pp"]
        policy = block[block.target_month.eq("2025-02")].iloc[0]
        summaries.append({
            **dict(zip(["model", "radius_m", "universe", "flow_class"], key)),
            **{field: policy[field] for field in ("actual", "predicted", "actual_denominator",
                                                 "predicted_denominator", "actual_share_percent",
                                                 "predicted_share_percent", "share_gap_pp")},
            "historical_min_pp": history.min(), "historical_max_pp": history.max(),
            "historical_mean_pp": history.mean(),
            "policy_rank_ascending_of_12": 1 + int((history < policy["share_gap_pp"]).sum()),
        })
    summary = pd.DataFrame(summaries)
    frame.to_csv(OUTPUT / "fold_share_gaps.csv", index=False)
    summary.to_csv(OUTPUT / "policy_summary.csv", index=False)
    pd.DataFrame(od_rows).to_csv(OUTPUT / "od_share_gaps.csv", index=False)
    audit = {
        **design, "source_manifest": source_manifest, "geography": geo_audit,
        "input_daily_cache_sha256": sha256(daily_path),
        "mapping_sha256": sha256(Path(rolling.DEFAULT_MAPPING)),
        "group_summary_rows": len(frame), "od_rows": len(od_rows),
        "all_frozen_balanced_model_metrics_match": True,
        "max_partition_share_gap_sum_error": float(frame.groupby(
            ["target_month", "model", "radius_m", "universe"])["share_gap_pp"].sum().abs().max()),
    }
    (OUTPUT / "run_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(summary[(summary.model == "balanced_ensemble") &
                  (summary.radius_m == PRIMARY_RADIUS)].to_string(index=False))


if __name__ == "__main__":
    main()
