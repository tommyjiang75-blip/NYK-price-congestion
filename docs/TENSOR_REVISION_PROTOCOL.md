# Tensor revision protocol

## Preserved versions

The code baseline is commit 436fd1c. The manuscript baseline is commit 68bb0ed, including the latest Overleaf changes.
Both repositories retain these versions on archive/pre-tensor-overhaul-20261114.
New results use outputs/tensor_revision. Existing results and source implementations remain unchanged.

## Evaluation rules

Model development uses February through December 2023, with the original 27-day information gap and 28-day horizon.
The primary selection criterion is mean monthly OD WAPE. Daily, pickup, drop-off, and subgroup errors remain separate diagnostics.
Candidate designs and all selection decisions use only 2023 outcomes. February 2025 outcomes never enter model development.
The 2024 benchmark was examined during earlier revisions. It is a reused historical benchmark, not an untouched confirmation sample.
January 2024 provides an additional nested audit, not an untouched confirmation sample.
Its December 5 cutoff requires hyperparameter selection to exclude the December 2023 target.
The initial full-2023 specification's January scores remain archived as exploratory results and are excluded from the reported benchmark.
The corrected January audit selects only on February through November 2023 before fitting its forecast.
The final specification and source hashes must be saved before evaluation of the improved model on 2024 or February 2025.
No post-evaluation changes to the selected specification are permitted without labeling a new exploratory analysis.

Training uses 365 days before each cutoff. A model with annual lagged covariates additionally needs the corresponding preceding year.
Every lagged covariate for a target date must precede the forecast cutoff. Target weather and target outcomes are excluded.
For February 2025, training ends before January 5, 2025.

## Planned comparisons

Baselines comprise annual seasonal, weekday mean, independent calendar ridge, graph calendar ridge, the existing balanced ensemble, and original CP.
Original CP ablations retain rank 12 and separately remove spatial and weekly penalties.
New-model experiments vary rank, spatial regularization, temporal regularization, and the forecasting mechanism on 2023 only.
Initialization sensitivity uses multiple seeds. Historical comparisons pair errors by target month, not by seed.
Runtime measurements include preprocessing and fitting. Inference is measured separately where the implementation permits this separation.
Parameter compression and runtime savings are distinct claims. Seasonal input storage must be counted separately from factor parameters.

## Decision and reporting

The manuscript rewrite starts only after the improved-model results are evaluated.
The selected tensor model remains the methodological subject even if a baseline forecasts better.
In that case, the manuscript reports the remaining performance gap and does not claim superiority.
Policy analyses use newly computed forecasts and retain subgroup error diagnostics.
Historical error ranges are not causal confidence intervals. Causal interpretation requires stable no-policy relationships and no unmodeled concurrent changes.
