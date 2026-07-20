#!/usr/bin/env python3
"""
Run the final continuous-time congestion-pricing tensor experiment one rank at a time.

This script intentionally does not fit rank 12 and rank 48 in the same model
execution. It launches two independent subprocesses, each using the 3-way
pickup x dropoff x continuous-time tensor with shape 265 x 265 x 2160.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


RANKS = (12, 48)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run rank 12 and rank 48 as separate continuous-time tensor jobs."
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=repo_root / "outputs")
    parser.add_argument("--figure-root", type=Path, default=repo_root / "figures")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--lambda-reg", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--forecast-method", choices=("hour-of-week", "var"), default="hour-of-week"
    )
    return parser.parse_args()


def run_one_rank(args: argparse.Namespace, rank: int) -> Path:
    script_path = Path(__file__).resolve().with_name(
        "nyc_congestion_pricing_continuous_time_tensor_completion.py"
    )
    method = args.forecast_method.replace("-", "_")
    output_dir = args.output_root / f"audited_prepolicy_rank{rank}_{method}"
    command = [
        sys.executable,
        str(script_path),
        "--rank",
        str(rank),
        "--iterations",
        str(args.iterations),
        "--lambda-reg",
        str(args.lambda_reg),
        "--seed",
        str(args.seed),
        "--forecast-method",
        args.forecast_method,
        "--output-dir",
        str(output_dir),
    ]
    if args.data_dir is not None:
        command.extend(["--data-dir", str(args.data_dir)])
    subprocess.run(command, check=True)
    return output_dir


def write_comparison(output_dirs: dict[int, Path], args: argparse.Namespace) -> None:
    method = args.forecast_method.replace("-", "_")
    comparison_dir = args.output_root / f"audited_final_comparison_{method}"
    figure_dir = args.figure_root / f"audited_final_comparison_{method}"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for rank in RANKS:
        result = pd.read_csv(output_dirs[rank] / f"final_result_rank{rank}.csv")
        rows.append(result.iloc[0].to_dict())
        rank_figure_dir = args.figure_root / f"audited_prepolicy_rank{rank}_{method}"
        rank_figure_dir.mkdir(parents=True, exist_ok=True)
        for filename in (
            f"outer_loop_loss_rank{rank}.png",
            f"inner_loop_loss_rank{rank}.png",
        ):
            shutil.copy2(output_dirs[rank] / filename, rank_figure_dir / filename)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(comparison_dir / "final_comparison.csv", index=False)

    runtime_columns = [
        "CP rank",
        "Full script runtime",
        "Data loading time",
        "Tensor construction time",
        "Model optimization time",
        "Plot/export time",
        "Total outer-loop runtime",
        "Average outer-loop runtime",
        "Total inner-loop runtime",
        "Average inner-loop runtime",
    ]
    comparison[runtime_columns].to_csv(comparison_dir / "runtime_summary.csv", index=False)

    counterfactual_columns = [
        "CP rank",
        "Predicted February 2025 without congestion pricing",
        "Observed February 2025 with congestion pricing",
        "Difference = Predicted - Observed",
        "Percent difference",
    ]
    counterfactual = comparison[counterfactual_columns]
    counterfactual.to_csv(comparison_dir / "counterfactual_summary.csv", index=False)
    (comparison_dir / "counterfactual_summary.txt").write_text(
        counterfactual.to_string(index=False) + "\n", encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    for rank in RANKS:
        outer = pd.read_csv(output_dirs[rank] / f"outer_loop_trace_rank{rank}.csv")
        outer = outer[outer["iteration"] > 0]
        ax.plot(
            outer["iteration"],
            outer["objective"],
            linewidth=1.8,
            label=f"rank {rank}",
        )
    ax.set_title("Outer-loop objective decrease by rank")
    ax.set_xlabel("Outer-loop iteration")
    ax.set_ylabel("Objective")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "rank12_vs_rank48_outer_loop_loss.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dirs = {rank: run_one_rank(args, rank) for rank in RANKS}
    write_comparison(output_dirs, args)


if __name__ == "__main__":
    main()
