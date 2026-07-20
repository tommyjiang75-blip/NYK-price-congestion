# Reproducibility audit

Audit date: 2026-07-20

## Scope

This audit compares the documented design, current source code, committed
outputs, and official policy timing. It does not certify a causal effect.

## High-priority findings

1. **Post-treatment leakage.** Congestion Relief Zone tolling began at
   00:00 on January 5, 2025. The legacy pipeline labeled all of January as
   pre-policy and used it to train the February counterfactual. The audited
   cutoff is now `2025-01-05 00:00:00`; training indices are `0..839`.
2. **Unforecast baseline factors.** With temporal regularization disabled,
   multiplicative updates drove every unobserved time-factor row to epsilon.
   A two-iteration reproduction predicted approximately 0.5 February trips.
   The code now forecasts all post-cutoff temporal factors for every model
   variant. The same smoke test then predicted approximately 2.18 million
   trips; this smoke value is not a converged research result.
3. **Output/source mismatch.** The committed legacy rank-12 output reports
   3,364,960.56 predicted February trips, which the pre-audit source at the
   repository head does not reproduce. Legacy outputs remain for provenance
   and must not be mixed with audited outputs.
4. **Causal overstatement.** A forecast-minus-observed difference is a model
   discrepancy, not a causal effect unless the counterfactual assumptions are
   justified. The paper now uses associational/counterfactual language and
   states the short pre-period, seasonality, policy anticipation, weather,
   holidays, and concurrent changes as limitations.
5. **Spatial graph interpretation.** The current graph is derived from
   observed OD connectivity, not geographic border adjacency. Documentation
   and the manuscript must call it a mobility-connectivity graph.
6. **Uncertainty.** The legacy pipeline reports point estimates only. A
   publishable analysis still needs rolling-origin placebo forecasts and
   uncertainty intervals based on historical pre-policy months.
7. **A-III stage separation.** The fine-scale regularized CP fit is saved as a
   diagnostic but does not feed the current reported counterfactual. The total
   comes from the coarse daily CP forecast and the hourly allocation comes
   from historical proportions. Documentation must not attribute the final
   estimate to the auxiliary fine fit.
8. **Recursive VAR instability.** In the audited 55-day horizon sensitivity
   run, recursive differenced-VAR factors exploded and implied 145.3 million
   February trips. That run fails a basic plausibility check. The stable
   default now uses pre-policy means for matching weekday/hour cells; recursive
   VAR forecasting remains available only as an explicit sensitivity option.
9. **Regularization scaling.** Setting both normalized regularization weights
   to 1.0 remained unstable even under the hour-of-week forecast and implied
   181.9 million trips. A numerical screen at 10 iterations identified
   `alpha_spatial = alpha_temporal = 1e-4` as a stable sensitivity setting; its
   full result is reported as sensitivity-only because historical tensor
   backtesting has not selected the weights.

## Data provenance

Raw yellow and green taxi Parquet files come from the official NYC Taxi and
Limousine Commission endpoint. Run:

```bash
python scripts/download_tlc_data.py --output-dir data/raw
```

The generated manifest records source URLs, byte sizes, row counts, row-group
counts, and SHA-256 hashes. Raw data and the manifest are excluded from Git.

## Result namespaces

- `outputs/continuous_*`, `outputs/green_*`, and existing aggregation folders:
  legacy, pre-audit outputs.
- `outputs/audited_*`: results generated after the policy-cutoff and temporal
  forecast fixes.
- `outputs/_tmp*`: disposable smoke tests, excluded from Git.

Never overwrite a legacy result directory with an audited run.

## Remaining work before a strong empirical claim

- Extend the training/evaluation window using historical TLC months.
- Run rolling-origin placebo forecasts entirely before January 5, 2025.
- Compare against transparent seasonal-naive and count-model baselines.
- Report MAE/RMSE/WAPE by hour and CRZ flow block, not only total demand.
- Quantify uncertainty and sensitivity to rank, random seed, cutoff, spatial
  aggregation, and temporal specification.
- Define the CRZ zone mapping from an authoritative spatial boundary rather
  than only a hand-maintained LocationID list.
