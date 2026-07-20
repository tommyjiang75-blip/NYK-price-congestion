#!/usr/bin/env python3
"""Run the audited 20-zone, nonnegative, and Poisson experiments in order."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=200)
    return parser.parse_args()


def run(command: list[str], cwd: Path) -> None:
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=cwd)


def main() -> None:
    args = parse_args()
    repo = Path(__file__).resolve().parents[1]
    scripts = repo / "sparsity_aggregation" / "scripts"
    outputs = repo / "sparsity_aggregation" / "outputs"
    aggregated = outputs / "audited_aggregated_20zone_tensor"
    ntc = outputs / "audited_20zone_nonnegative_tensor_completion"
    poisson = outputs / "audited_20zone_poisson_tensor_completion"
    common = ["--rank", str(args.rank), "--iterations", str(args.iterations)]

    run(
        [
            sys.executable,
            str(scripts / "run_20zone_aggregation_experiment.py"),
            "--data-dir",
            str(args.data_dir),
            "--output-dir",
            str(aggregated),
            *common,
        ],
        repo,
    )
    run(
        [
            sys.executable,
            str(scripts / "run_20zone_nonnegative_tensor_completion.py"),
            "--aggregated-dir",
            str(aggregated),
            "--output-dir",
            str(ntc),
            *common,
        ],
        repo,
    )
    run(
        [
            sys.executable,
            str(scripts / "run_20zone_poisson_tensor_completion.py"),
            "--aggregated-dir",
            str(aggregated),
            "--ntc-dir",
            str(ntc),
            "--output-dir",
            str(poisson),
            *common,
        ],
        repo,
    )


if __name__ == "__main__":
    main()
