# NYC Taxi Forecasting Improvement Plan - Phase 2 Clipping Diagnostic

## Scope

- Lightweight diagnostic only.
- No models were retrained.
- The full benchmark was not rerun.
- The forecasting pipeline was not changed.

Actuals used for metric calculation: `/Users/tommy/Downloads/yellow_tripdata_2025-02.parquet`

## Existing Prediction Outputs Analyzed

- `aIII_coarse_to_fine`: `/Users/tommy/Coding/NYK-price-congestion/outputs/continuous_time_rank12_coarse_to_fine_AIII/disaggregated_hourly_counterfactual_february.npz` key `hourly_prediction`
- `aIII_debug_corrected`: `/Users/tommy/Coding/NYK-price-congestion/outputs/continuous_time_rank12_coarse_to_fine_AIII_debug_corrected/disaggregated_hourly_counterfactual_february.npz` key `hourly_prediction`
- `aIII_full_training`: `/Users/tommy/Coding/NYK-price-congestion/outputs/continuous_time_rank12_coarse_to_fine_AIII_full_training/disaggregated_hourly_counterfactual_february.npz` key `hourly_prediction`

## Graph Outputs Without Saved Cell-Level Predictions

- `outputs/continuous_time_rank12_spatial_temporal_regularized`
- `outputs/continuous_time_rank12_spatial_temporal_reweighted`
- `outputs/green_taxi_rank12_spatial_temporal_reweighted`

## Raw Prediction Diagnostics

| model | negative_count_before_clipping | negative_percentage_before_clipping | minimum_prediction_before_clipping | maximum_prediction_before_clipping | total_predicted_demand_before_clipping | total_predicted_demand_after_clipping | total_predicted_demand_change_after_clipping |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aIII_coarse_to_fine | 0 | 0.000000 | 0.000000 | 95.596748 | 3193524.576952 | 3193524.576952 | 0.000000 |
| aIII_debug_corrected | 0 | 0.000000 | 0.000000 | 95.596741 | 3193524.577127 | 3193524.577127 | 0.000000 |
| aIII_full_training | 0 | 0.000000 | 0.000000 | 95.596748 | 3193524.576952 | 3193524.576952 | 0.000000 |

## Before vs After Clipping Metrics

| model | daily_wape_before_clipping | daily_wape_after_clipping | pickup_wape_before_clipping | pickup_wape_after_clipping | dropoff_wape_before_clipping | dropoff_wape_after_clipping | od_wape_before_clipping | od_wape_after_clipping | poisson_deviance_before_clipping | poisson_deviance_after_clipping |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aIII_coarse_to_fine | 10.999716 | 10.999716 | 12.972957 | 12.972957 | 12.092304 | 12.092304 | 22.103998 | 22.103998 | 0.119098 | 0.119098 |
| aIII_debug_corrected | 10.999716 | 10.999716 | 12.972956 | 12.972956 | 12.092304 | 12.092304 | 22.103998 | 22.103998 | 0.119098 | 0.119098 |
| aIII_full_training | 10.999716 | 10.999716 | 12.972957 | 12.972957 | 12.092304 | 12.092304 | 22.103998 | 22.103998 | 0.119098 | 0.119098 |

## Graph Regularization Strength

No existing alpha sweep artifacts were found. `negative_prediction_fraction_vs_alpha.png` and `forecast_metrics_vs_alpha.png` were not generated.

## Conclusion

For the cached graph prediction arrays available in this repository, clipping is a no-op.
Negative prediction count is zero, total predicted demand is unchanged, and before/after metrics are identical.
Therefore, the current performance improvement visible in these cached graph outputs is not mainly caused by clipping negative predictions.
The evidence points to the graph/forecasting procedure itself, with the limitation that some graph-regularized runs saved only aggregate summaries rather than cell-level prediction arrays.
