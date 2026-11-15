# Reproducing the tensor revision

## Environment and inputs

The experiments use Python 3.13 with the repository virtual environment.
Install the declared dependencies in an isolated environment:

    python -m venv .venv
    .venv/bin/pip install -r requirements-dev.txt

Use one BLAS and OpenMP thread for reproducible timings:

    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=1

The primary input is data/processed/daily_od_20zone_2021_2025.parquet.
Scaling also uses data/processed/daily_od_265zone_2022_2025.parquet.
The distance cache derives from the same raw yellow-taxi files and conserves all 157,089,000 retained records.
The existing downloader and cache commands in the repository README construct these inputs from official TLC files.
Raw files and Parquet caches are not stored in Git.

## Source and output layout

- scripts/structured_tensor.py defines the objective, gradients, initialization, fitting, and forecasting.
- scripts/run_tensor_revision.py runs development, freezes the selected specification, and evaluates it.
- outputs/tensor_revision/frozen_model.json records the selected configuration and hashes.
- outputs/tensor_revision/analysis contains publication metrics, paired comparisons, subgroup errors, and policy estimates.
- outputs/tensor_revision/figures contains vector figures, previews, and statistical documentation.
- The companion paper repository contains generated tables, the eight-page submission, and the extended manuscript.

The model source must match its frozen hash before evaluation. Do not overwrite the frozen specification after examining policy outcomes.
Existing stages resume completed runs. The freeze command refuses to replace an existing frozen specification.

## Development and reproduction

Run the numerical audit and tests:

    .venv/bin/python scripts/audit_tensor_revision.py
    .venv/bin/python -m pytest -q

The original reproduction uses the unchanged rolling implementation:

    .venv/bin/python scripts/rolling_tensor_backtest.py --output-dir outputs/tensor_revision/reproduction --target-start 2024-02 --target-end 2024-12 --ranks 12 --spatial-alphas 0.1 --temporal-alphas 1 --train-days 365 --seeds 101 202 303 404 505 --iterations 100

The final development grid can be reproduced with:

    .venv/bin/python scripts/run_tensor_revision.py balanced --workers 6

Earlier exploratory stages are development, refinement, final_grid, and regularization.
They use 2023 outcomes only. The final balanced stage determines the frozen model.
When no frozen specification exists, create it after the complete balanced stage:

    .venv/bin/python scripts/run_tensor_revision.py freeze

The selected rank is 32. Calendar shrinkage is 10, spatial and weekly weights are 0.001, and factor ridge is 0.0001.
The loss uses inverse-square-root weights from training OD means, with a floor of 0.01 after count normalization.
The optimizer uses signed factors, balanced initialization, and a 2,000-iteration budget.
Annual-lag components are disabled. Calendar features alone determine future temporal factors.

## Frozen evaluation and policy analysis

Run these commands after freezing:

    .venv/bin/python scripts/run_tensor_revision.py evaluation --workers 6
    .venv/bin/python scripts/run_tensor_revision.py policy --workers 3
    .venv/bin/python scripts/run_tensor_revision.py baselines
    .venv/bin/python scripts/revision_complete_cp_seeds.py
    .venv/bin/python scripts/revision_calendar_control.py
    .venv/bin/python scripts/revision_ablation.py
    .venv/bin/python scripts/revision_nested_january.py
    .venv/bin/python scripts/revision_efficiency.py
    .venv/bin/python scripts/revision_distance_cache.py
    .venv/bin/python scripts/revision_distance_evaluation.py

The calendar control selects its ridge parameter on 2023 before evaluating later targets.
January 2024 requires a nested selection that excludes December 2023 outcomes. Only the corrected nested audit is reported.
The main benchmark remains February through December 2024. It is a reused benchmark, not a pristine holdout.
Policy analysis uses seed 101. Other seeds measure optimization sensitivity and do not form a forecasting ensemble.

Regenerate the analysis and manuscript assets:

    .venv/bin/python scripts/revision_analysis.py
    .venv/bin/python scripts/revision_calibration.py
    .venv/bin/python scripts/export_revision_tables.py
    .venv/bin/python scripts/plot_tensor_revision.py
    .venv/bin/python scripts/validate_tensor_revision.py
    .venv/bin/python scripts/revision_manifest.py

The plotting and table scripts expect the paper repository beside the code repository.
PDF and PNG figures are both exported. Figure statistics document all filters and replicate definitions.
The manifest records package versions, CPU information, and artifact hashes.

Compile from the paper directory:

    tectonic --keep-logs main.tex
    tectonic --keep-logs full_manuscript.tex
    pdfinfo main.pdf

## Interpretation and timing

The tensor model does not outperform the balanced ensemble or the retuned calendar control in OD WAPE.
Its stored coefficients are fewer, but measured fitting times and peak process memory do not show a general computational advantage.
The 2,000-iteration solution does not satisfy the strict optimizer tolerance. Longer-budget diagnostics quantify the remaining sensitivity.
Historical uncertainty describes prediction errors, not causal identification.
Monthly subgroup WAPE and daily OD WAPE have different aggregation levels and must not be compared as identical metrics.

Do not run baseline generation and additional-seed generation against the same output file concurrently.
Scaling timings run serially. They use three repeats at 20 zones and one repeat at each larger resolution.
The machine is shared, so these measurements are empirical timings rather than hardware-independent complexity claims.
