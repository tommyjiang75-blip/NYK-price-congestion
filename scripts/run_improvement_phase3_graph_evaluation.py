#!/usr/bin/env python3
"""
Phase 3 graph-structure evaluation for NYC taxi forecasting.

This script keeps the existing continuous-time CP forecasting procedure fixed
and changes only the spatial graph supplied to the graph regularizer. It writes
all outputs under outputs/improvement_phase3/ and does not modify benchmark
outputs.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import nyc_congestion_pricing_continuous_time_tensor_completion as ct


METRIC_COLUMNS = [
    "daily_wape",
    "pickup_wape",
    "dropoff_wape",
    "od_wape",
    "poisson_deviance",
]
EPS = 1e-9


@dataclass(frozen=True)
class GraphSpec:
    graph_id: str
    graph_type: str
    description: str
    parameter_name: str = ""
    parameter_value: float | int | str | None = None


@dataclass(frozen=True)
class PreparedData:
    train: ct.TrainingTensor
    february: ct.SparseTensor
    mobility_weights: np.ndarray
    actual_aggregates: dict[str, np.ndarray]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 graph-structure evaluation without changing the forecasting framework."
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_DIR / "outputs" / "improvement_phase3",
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
    parser.add_argument("--knn-values", type=str, default="3,5,10")
    parser.add_argument("--thresholds", type=str, default="10,50,100")
    parser.add_argument(
        "--geo-path",
        type=Path,
        default=None,
        help="Optional local taxi-zone polygon file for geographic adjacency.",
    )
    parser.add_argument(
        "--graphs",
        type=str,
        default="all",
        help="Comma-separated graph ids to run, or 'all'.",
    )
    parser.add_argument(
        "--structure-only",
        action="store_true",
        help="Only export graph statistics; do not train forecasting models.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing per-graph metrics in the output directory.",
    )
    return parser.parse_args()


def parse_number_list(text: str, cast: Callable[[str], float | int]) -> list:
    values = []
    for item in text.split(","):
        item = item.strip()
        if item:
            values.append(cast(item))
    return values


def actual_aggregates(actual: ct.SparseTensor) -> dict[str, np.ndarray]:
    return {
        "daily": np.bincount(
            (actual.time_index - ct.FEBRUARY_START_INDEX) // 24,
            weights=actual.values,
            minlength=28,
        ).astype(np.float64),
        "pickup": np.bincount(actual.pickup, weights=actual.values, minlength=ct.N_ZONES).astype(np.float64),
        "dropoff": np.bincount(actual.dropoff, weights=actual.values, minlength=ct.N_ZONES).astype(np.float64),
        "od": np.bincount(
            actual.pickup * ct.N_ZONES + actual.dropoff,
            weights=actual.values,
            minlength=ct.N_ZONES * ct.N_ZONES,
        ).reshape(ct.N_ZONES, ct.N_ZONES).astype(np.float64),
    }


def wape(predicted: np.ndarray, actual: np.ndarray) -> float:
    denom = float(actual.sum())
    return 100.0 * float(np.abs(predicted - actual).sum()) / denom if denom else np.nan


def poisson_deviance(
    model: ct.CPModel,
    train: ct.TrainingTensor,
    actual: ct.SparseTensor,
    predicted_total: float,
) -> float:
    mu = ct.sparse_prediction_values(
        actual.pickup,
        actual.dropoff,
        actual.time_index,
        model.pickup,
        model.dropoff,
        model.time_factor,
        scale=train.value_scale,
    )
    mu = np.maximum(mu.astype(np.float64), EPS)
    y = actual.values.astype(np.float64)
    total = 2.0 * (float(np.sum(y * np.log(y / mu))) - float(y.sum()) + predicted_total)
    return total / float(ct.N_ZONES * ct.N_ZONES * len(ct.FEBRUARY_TIME))


def prediction_aggregates(model: ct.CPModel, train: ct.TrainingTensor) -> dict[str, np.ndarray | float]:
    feb_c = model.time_factor[ct.FEBRUARY_TIME].astype(np.float64)
    pickup = model.pickup.astype(np.float64)
    dropoff = model.dropoff.astype(np.float64)
    scale = train.value_scale
    rank_weights_by_hour = feb_c * pickup.sum(axis=0)[None, :] * dropoff.sum(axis=0)[None, :]
    hourly = rank_weights_by_hour.sum(axis=1) * scale
    daily = hourly.reshape(28, 24).sum(axis=1)
    time_sum = feb_c.sum(axis=0)
    pickup_totals = pickup @ (dropoff.sum(axis=0) * time_sum) * scale
    dropoff_totals = dropoff @ (pickup.sum(axis=0) * time_sum) * scale
    od = (pickup * time_sum[None, :]) @ dropoff.T * scale
    total = float(daily.sum())
    return {
        "daily": daily,
        "pickup": pickup_totals,
        "dropoff": dropoff_totals,
        "od": od,
        "total": total,
    }


def forecast_metrics(model: ct.CPModel, train: ct.TrainingTensor, actual: ct.SparseTensor, actual_aggs: dict[str, np.ndarray]) -> dict[str, float]:
    pred = prediction_aggregates(model, train)
    total = float(pred["total"])
    return {
        "daily_wape": wape(np.asarray(pred["daily"]), actual_aggs["daily"]),
        "pickup_wape": wape(np.asarray(pred["pickup"]), actual_aggs["pickup"]),
        "dropoff_wape": wape(np.asarray(pred["dropoff"]), actual_aggs["dropoff"]),
        "od_wape": wape(np.asarray(pred["od"]), actual_aggs["od"]),
        "poisson_deviance": poisson_deviance(model, train, actual, total),
        "predicted_total_trips": total,
        "actual_total_trips": actual.total_trips,
    }


def mobility_weight_matrix(train: ct.TrainingTensor) -> np.ndarray:
    weights = np.zeros((ct.N_ZONES, ct.N_ZONES), dtype=np.float64)
    np.add.at(weights, (train.pickup, train.dropoff), train.values.astype(np.float64) * train.value_scale)
    weights = weights + weights.T
    np.fill_diagonal(weights, 0.0)
    return weights


def normalize_for_regularizer(raw_adjacency: np.ndarray) -> ct.SpatialGraph:
    adjacency = np.asarray(raw_adjacency, dtype=np.float64).copy()
    np.fill_diagonal(adjacency, 0.0)
    adjacency = np.maximum(adjacency, 0.0)
    adjacency = np.maximum(adjacency, adjacency.T)
    degree = adjacency.sum(axis=1)
    positive = degree > 0
    scale = np.ones_like(degree)
    scale[positive] = 1.0 / np.sqrt(degree[positive])
    adjacency = adjacency * scale[:, None] * scale[None, :]
    degree = adjacency.sum(axis=1)
    return ct.SpatialGraph(adjacency=adjacency, degree=degree)


def current_graph(weights: np.ndarray) -> np.ndarray:
    return (weights > 0).astype(np.float64)


def knn_graph(weights: np.ndarray, k: int) -> np.ndarray:
    graph = np.zeros_like(weights, dtype=np.float64)
    for node in range(weights.shape[0]):
        row = weights[node].copy()
        row[node] = 0.0
        positive = np.flatnonzero(row > 0)
        if positive.size == 0:
            continue
        top = positive[np.argsort(row[positive])[-min(k, positive.size) :]]
        graph[node, top] = row[top]
    graph = np.maximum(graph, graph.T)
    np.fill_diagonal(graph, 0.0)
    return graph


def threshold_graph(weights: np.ndarray, threshold: float) -> np.ndarray:
    graph = np.where(weights > threshold, weights, 0.0)
    np.fill_diagonal(graph, 0.0)
    return graph


def geographic_graph(path: Path) -> np.ndarray:
    try:
        import geopandas as gpd
    except Exception as exc:  # pragma: no cover - depends on optional local env
        raise RuntimeError("geopandas/shapely are required for geographic adjacency") from exc

    zones = gpd.read_file(path)
    id_columns = [col for col in zones.columns if col.lower() in {"locationid", "location_id", "locationid"}]
    if not id_columns:
        raise ValueError(f"Could not find a LocationID column in {path}")
    id_col = id_columns[0]
    zones = zones[zones[id_col].between(1, ct.N_ZONES)].copy()
    zones[id_col] = zones[id_col].astype(int)
    zones = zones.set_index(id_col).sort_index()
    graph = np.zeros((ct.N_ZONES, ct.N_ZONES), dtype=np.float64)
    spatial_index = zones.sindex
    for loc_id, geom in zones.geometry.items():
        if geom is None or geom.is_empty:
            continue
        candidates = zones.iloc[list(spatial_index.query(geom, predicate="touches"))]
        for other_id in candidates.index:
            if int(other_id) == int(loc_id):
                continue
            graph[int(loc_id) - 1, int(other_id) - 1] = 1.0
    graph = np.maximum(graph, graph.T)
    np.fill_diagonal(graph, 0.0)
    return graph


def connected_components(binary_adjacency: np.ndarray) -> tuple[int, int]:
    n = binary_adjacency.shape[0]
    seen = np.zeros(n, dtype=bool)
    components = 0
    largest = 0
    neighbors = [np.flatnonzero(binary_adjacency[i]) for i in range(n)]
    for start in range(n):
        if seen[start]:
            continue
        components += 1
        stack = [start]
        seen[start] = True
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            for nbr in neighbors[node]:
                if not seen[nbr]:
                    seen[nbr] = True
                    stack.append(int(nbr))
        largest = max(largest, size)
    return components, largest


def graph_stats(spec: GraphSpec, raw_graph: np.ndarray, available: bool = True, reason: str = "") -> dict:
    binary = raw_graph > 0
    np.fill_diagonal(binary, False)
    edge_count = int(np.triu(binary, k=1).sum())
    weighted_degree = raw_graph.sum(axis=1)
    unweighted_degree = binary.sum(axis=1)
    components, largest = connected_components(binary)
    positive_weights = raw_graph[np.triu(binary, k=1)]
    return {
        "graph_id": spec.graph_id,
        "graph_type": spec.graph_type,
        "description": spec.description,
        "parameter_name": spec.parameter_name,
        "parameter_value": spec.parameter_value,
        "available": bool(available),
        "unavailable_reason": reason,
        "number_of_nodes": ct.N_ZONES,
        "number_of_edges": edge_count,
        "average_degree": float(unweighted_degree.mean()),
        "max_degree": int(unweighted_degree.max()) if unweighted_degree.size else 0,
        "connected_components": int(components),
        "largest_component_nodes": int(largest),
        "total_edge_weight": float(positive_weights.sum()) if positive_weights.size else 0.0,
        "min_edge_weight": float(positive_weights.min()) if positive_weights.size else np.nan,
        "median_edge_weight": float(np.median(positive_weights)) if positive_weights.size else np.nan,
        "max_edge_weight": float(positive_weights.max()) if positive_weights.size else np.nan,
    }


def load_data(data_dir: Path | None) -> PreparedData:
    paths = ct.resolve_parquet_paths(data_dir)
    raw = {month: ct.load_month_dataframe(paths[month]) for month in ["2024-12", "2025-01", "2025-02"]}
    tensors = {
        month: ct.construct_month_sparse(month, raw[month][0], raw[month][1])
        for month in ["2024-12", "2025-01", "2025-02"]
    }
    train = ct.build_training_tensor(ct.concatenate_sparse([tensors["2024-12"], tensors["2025-01"]]))
    february = tensors["2025-02"]
    weights = mobility_weight_matrix(train)
    return PreparedData(
        train=train,
        february=february,
        mobility_weights=weights,
        actual_aggregates=actual_aggregates(february),
    )


def build_specs(args: argparse.Namespace) -> list[GraphSpec]:
    specs = [
        GraphSpec("no_graph", "No Graph Baseline", "Spatial graph regularization disabled."),
        GraphSpec("current_mobility", "Current Mobility Graph", "Existing binary mobility graph from observed training OD pairs."),
    ]
    for k in parse_number_list(args.knn_values, int):
        specs.append(GraphSpec(f"knn_k{k}", "k-Nearest Neighbor Graph", f"Strongest {k} mobility links per node, symmetrized.", "k", k))
    for threshold in parse_number_list(args.thresholds, float):
        label = str(int(threshold)) if float(threshold).is_integer() else str(threshold).replace(".", "p")
        specs.append(GraphSpec(f"threshold_{label}", "Threshold Graph", f"Mobility edges with training-period weight > {threshold}.", "threshold", threshold))
    specs.append(GraphSpec("geographic_adjacency", "Geographic Adjacency Graph", "Taxi zones connected when their polygons touch."))
    if args.graphs != "all":
        selected = {item.strip() for item in args.graphs.split(",") if item.strip()}
        specs = [spec for spec in specs if spec.graph_id in selected]
    return specs


def raw_graph_for_spec(spec: GraphSpec, data: PreparedData, geo_path: Path | None) -> tuple[np.ndarray, bool, str]:
    weights = data.mobility_weights
    if spec.graph_id == "no_graph":
        return np.zeros_like(weights), True, ""
    if spec.graph_id == "current_mobility":
        return current_graph(weights), True, ""
    if spec.graph_id.startswith("knn_k"):
        return knn_graph(weights, int(spec.parameter_value)), True, ""
    if spec.graph_id.startswith("threshold_"):
        return threshold_graph(weights, float(spec.parameter_value)), True, ""
    if spec.graph_id == "geographic_adjacency":
        if geo_path is None:
            return np.zeros_like(weights), False, "No --geo-path was supplied and no local taxi-zone geometry file was found."
        try:
            return geographic_graph(geo_path.expanduser().resolve()), True, ""
        except Exception as exc:
            return np.zeros_like(weights), False, str(exc)
    raise ValueError(f"Unsupported graph spec: {spec.graph_id}")


def run_model_for_graph(
    spec: GraphSpec,
    raw_graph: np.ndarray,
    data: PreparedData,
    args: argparse.Namespace,
) -> tuple[ct.CPModel, dict]:
    original_builder = ct.build_spatial_graph
    regularized_graph = normalize_for_regularizer(raw_graph)
    try:
        ct.build_spatial_graph = lambda train: regularized_graph
        start = time.perf_counter()
        model = ct.fit_nonnegative_cp(
            train=data.train,
            rank=args.rank,
            iterations=args.iterations,
            lambda_reg=args.lambda_reg,
            gamma=args.gamma,
            spatial_regularization_enabled=spec.graph_id != "no_graph",
            temporal_regularization_enabled=True,
            temporal_lag_order=args.temporal_lag_order,
            differencing_lag=args.differencing_lag,
            temporal_ridge=args.temporal_ridge,
            alpha_rec=args.alpha_rec,
            alpha_spatial=args.alpha_spatial if spec.graph_id != "no_graph" else 0.0,
            alpha_temporal=args.alpha_temporal,
            seed=args.seed,
        )
        runtime = time.perf_counter() - start
    finally:
        ct.build_spatial_graph = original_builder
    metrics = forecast_metrics(model, data.train, data.february, data.actual_aggregates)
    metrics.update(
        {
            "graph_id": spec.graph_id,
            "graph_type": spec.graph_type,
            "parameter_name": spec.parameter_name,
            "parameter_value": spec.parameter_value,
            "rank": args.rank,
            "iterations": args.iterations,
            "spatial_regularization_enabled": spec.graph_id != "no_graph",
            "temporal_regularization_enabled": True,
            "alpha_rec": args.alpha_rec,
            "alpha_spatial": args.alpha_spatial if spec.graph_id != "no_graph" else 0.0,
            "alpha_temporal": args.alpha_temporal,
            "runtime_seconds": runtime,
            "model_training_time_seconds": model.runtime["total_training_time_seconds"],
            "final_objective": model.final_objective,
            "initial_objective": model.initial_objective,
            "objective_reduction_pct": model.objective_reduction_pct,
        }
    )
    return model, metrics


def save_model_artifacts(model: ct.CPModel, output_dir: Path, graph_id: str) -> None:
    artifact_dir = output_dir / "trained_factors"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        artifact_dir / f"{graph_id}_rank{model.rank}_factors.npz",
        pickup_factor=model.pickup,
        dropoff_factor=model.dropoff,
        time_factor=model.time_factor,
        rank=np.asarray(model.rank),
        iterations=np.asarray(model.iterations),
        alpha_spatial=np.asarray(model.alpha_spatial),
        alpha_temporal=np.asarray(model.alpha_temporal),
    )
    pd.DataFrame(model.outer_history).to_csv(output_dir / f"{graph_id}_outer_loop_trace.csv", index=False)
    pd.DataFrame([model.runtime]).to_csv(output_dir / f"{graph_id}_runtime.csv", index=False)


def load_cached_metrics(output_dir: Path, graph_id: str) -> dict | None:
    path = output_dir / f"{graph_id}_forecast_metrics.csv"
    if not path.exists():
        return None
    data = pd.read_csv(path)
    if data.empty:
        return None
    return data.iloc[0].to_dict()


def write_figures(structure: pd.DataFrame, performance: pd.DataFrame, output_dir: Path) -> None:
    available_structure = structure[structure["available"]].copy()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(available_structure["graph_id"], available_structure["number_of_edges"], color="#4c78a8")
    ax.set_ylabel("Number of undirected edges")
    ax.set_title("Graph Edge Comparison")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "graph_edge_comparison.png", dpi=180)
    plt.close(fig)

    if not performance.empty:
        fig, axes = plt.subplots(1, len(METRIC_COLUMNS), figsize=(18, 4.8))
        for ax, metric in zip(axes, METRIC_COLUMNS):
            ax.bar(performance["graph_id"], performance[metric], color="#59a14f")
            ax.set_title(metric.replace("_", " ").title())
            ax.tick_params(axis="x", rotation=35)
            ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / "graph_metric_comparison.png", dpi=180)
        plt.close(fig)


def write_summary(
    structure: pd.DataFrame,
    performance: pd.DataFrame,
    output_dir: Path,
    commands: list[str],
    runtime_seconds: float,
) -> None:
    if performance.empty:
        merged = structure.copy()
        for metric in METRIC_COLUMNS:
            merged[metric] = np.nan
    else:
        merged = structure.merge(
            performance,
            on=["graph_id", "graph_type", "parameter_name", "parameter_value"],
            how="left",
        )
    comparison_cols = [
        "graph_type",
        "graph_id",
        "number_of_edges",
        "average_degree",
        "connected_components",
        "daily_wape",
        "pickup_wape",
        "dropoff_wape",
        "od_wape",
        "poisson_deviance",
    ]
    if performance.empty:
        no_graph = pd.DataFrame()
        graph_perf = pd.DataFrame()
        current = pd.DataFrame()
    else:
        no_graph = performance[performance["graph_id"] == "no_graph"]
        graph_perf = performance[performance["graph_id"] != "no_graph"].copy()
        current = performance[performance["graph_id"] == "current_mobility"]
    best = graph_perf.sort_values("poisson_deviance").head(1) if not graph_perf.empty else pd.DataFrame()
    lines = [
        "# NYC Taxi Forecasting Improvement Plan - Phase 3 Summary",
        "",
        "## Scope",
        "",
        "- Forecasting model framework unchanged.",
        "- Phase 4 count-aware models were not implemented.",
        "- Original benchmark result files were not modified.",
        "- Only the spatial graph supplied to the existing graph regularizer was changed.",
        "",
        "## Commands Executed",
        "",
    ]
    lines.extend(f"- `{command}`" for command in commands)
    lines.extend(["", f"Total Phase 3 script runtime: `{runtime_seconds:.3f}` seconds", ""])
    lines.extend(["## Comparison Table", "", merged[comparison_cols].to_markdown(index=False, floatfmt=".6f"), ""])
    lines.extend(["## Unavailable Graphs", ""])
    unavailable = structure[~structure["available"]]
    if unavailable.empty:
        lines.append("_None._")
    else:
        for row in unavailable.itertuples(index=False):
            lines.append(f"- `{row.graph_id}`: {row.unavailable_reason}")
    lines.extend(["", "## Interpretation", ""])
    if no_graph.empty or graph_perf.empty:
        lines.append("Forecasting comparisons are incomplete because no graph-model performance rows were generated.")
    else:
        no_graph_poisson = float(no_graph["poisson_deviance"].iloc[0])
        best_row = best.iloc[0]
        current_row = current.iloc[0] if not current.empty else None
        lines.append(
            f"1. Adding a graph improves over no graph if its metric is lower. The best graph by Poisson deviance is `{best_row['graph_id']}` "
            f"({best_row['poisson_deviance']:.6f}) versus no graph ({no_graph_poisson:.6f})."
        )
        if current_row is not None:
            current_edges = int(structure.loc[structure["graph_id"] == "current_mobility", "number_of_edges"].iloc[0])
            possible_edges = ct.N_ZONES * (ct.N_ZONES - 1) // 2
            density = current_edges / possible_edges if possible_edges else np.nan
            lines.append(
                f"2. The current mobility graph has {current_edges} edges, density {density:.3f}, and average degree "
                f"{float(structure.loc[structure['graph_id'] == 'current_mobility', 'average_degree'].iloc[0]):.3f}."
            )
        sparse = graph_perf[graph_perf["graph_type"].isin(["k-Nearest Neighbor Graph", "Threshold Graph"])]
        if not sparse.empty:
            sparse_best = sparse.sort_values("poisson_deviance").iloc[0]
            lines.append(
                f"3. The best sparse graph by Poisson deviance is `{sparse_best['graph_id']}` "
                f"({sparse_best['poisson_deviance']:.6f})."
            )
        geo = performance[performance["graph_id"] == "geographic_adjacency"]
        if geo.empty:
            lines.append("4. Geographic adjacency could not be evaluated because no local taxi-zone geometry file/dependencies were available.")
        else:
            lines.append(
                f"4. Geographic adjacency Poisson deviance is {float(geo['poisson_deviance'].iloc[0]):.6f}."
            )
        recommendation = best_row["graph_id"]
        lines.extend(["", "## Recommended Graph Structure", "", f"`{recommendation}` based on lowest Poisson deviance in the completed Phase 3 comparison."])
    (output_dir / "phase3_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    start = time.perf_counter()
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    command = "python " + " ".join([str(Path(__file__).relative_to(REPO_DIR)), *sys.argv[1:]])
    commands = [command]

    print("Loading data and constructing training tensor", flush=True)
    data = load_data(args.data_dir)
    specs = build_specs(args)

    structure_rows = []
    performance_rows = []
    for spec in specs:
        raw_graph, available, reason = raw_graph_for_spec(spec, data, args.geo_path)
        stats = graph_stats(spec, raw_graph, available=available, reason=reason)
        structure_rows.append(stats)
        print(
            f"Graph {spec.graph_id}: available={available}, edges={stats['number_of_edges']}, "
            f"components={stats['connected_components']}",
            flush=True,
        )
        if args.structure_only or not available:
            continue
        cached = load_cached_metrics(output_dir, spec.graph_id) if args.resume else None
        if cached is not None:
            print(f"  reusing cached metrics for {spec.graph_id}", flush=True)
            performance_rows.append(cached)
            continue
        print(f"  fitting fixed model with graph={spec.graph_id}", flush=True)
        model, metrics = run_model_for_graph(spec, raw_graph, data, args)
        performance_rows.append(metrics)
        pd.DataFrame([metrics]).to_csv(output_dir / f"{spec.graph_id}_forecast_metrics.csv", index=False)
        save_model_artifacts(model, output_dir, spec.graph_id)

    structure = pd.DataFrame(structure_rows)
    performance = pd.DataFrame(performance_rows)
    structure.to_csv(output_dir / "graph_structure_comparison.csv", index=False)
    performance.to_csv(output_dir / "forecasting_performance_comparison.csv", index=False)
    write_figures(structure, performance, output_dir)
    runtime = time.perf_counter() - start
    write_summary(structure, performance, output_dir, commands, runtime)

    print("")
    print("Graph structure comparison")
    print(structure.to_string(index=False))
    if not performance.empty:
        print("")
        print("Forecasting performance comparison")
        cols = ["graph_id", *METRIC_COLUMNS, "runtime_seconds"]
        print(performance[cols].to_string(index=False))
    print("")
    print(f"Saved Phase 3 outputs to: {output_dir}")


if __name__ == "__main__":
    main()
