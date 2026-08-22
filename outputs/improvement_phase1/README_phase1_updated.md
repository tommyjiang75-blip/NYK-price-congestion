# NYC Congestion Pricing Tensor Analysis

This repository contains scripts and selected results for analyzing New York City yellow taxi trips around the start of NYC congestion pricing. The project now includes baseline forecasting comparisons, the continuous-time tensor completion model, and the RO-A extensions:

- A-I spatial regularization over pickup and dropoff latent factors.
- A-II temporal autoregressive regularization over the hourly time factor.
- Loss reweighting/scaling so reconstruction, spatial, temporal, and total losses can be optimized and plotted on comparable scales.
- A-III coarse-to-fine hierarchical forecasting with probability disaggregation.
- A 20-zone sparsity aggregation experiment with CRZ/non-CRZ separation checks.
- Non-negative and Poisson tensor completion variants for count-valued OD-hour tensors.
- Yellow taxi and green taxi comparison workflows.

Raw TLC parquet datasets are not included.

## Phase 1 Reporting Update

Phase 1 of the forecasting improvement plan is reporting-only. It adds a weekday mean baseline to the validation reports and corrects the interpretation of the balanced seasonal-graph model. The corrected interpretation is:

- Weekday mean performs best on some aggregate/count metrics.
- Balanced seasonal-graph improves selected spatial forecasting metrics.
- Model claims should be tied to the metric and validation fold being discussed.

Run the Phase 1 evaluation:

```bash
python scripts/run_improvement_phase1_evaluation.py \
  --data-dir ~/Downloads \
  --output-dir outputs/improvement_phase1
```

If the TLC parquet files are not already present, the script can download the required validation files into the supplied data directory:

```bash
python scripts/run_improvement_phase1_evaluation.py \
  --data-dir /private/tmp/nyc_taxi_phase1_data \
  --download-missing \
  --output-dir outputs/improvement_phase1
```

Phase 1 outputs are kept separate from prior benchmark artifacts:

- `outputs/improvement_phase1/phase1_evaluation_metrics.csv`
- `outputs/improvement_phase1/phase1_comparison_by_fold.csv`
- `outputs/improvement_phase1/phase1_summary_statistics.csv`
- `outputs/improvement_phase1/phase1_win_counts.csv`
- `outputs/improvement_phase1/phase1_average_metric_comparison.png`
- `outputs/improvement_phase1/summary_report.md`

## Repository Structure

- `scripts/`: Python scripts for tensor construction, exploratory models, and the final continuous-time tensor completion experiment.
- `outputs/`: selected CSV summaries, runtime summaries, counterfactual summaries, and optimization traces.
- `figures/`: selected PNG loss curves and comparison figures.
- `sparsity_aggregation/`: 20-zone aggregation, non-negative tensor completion, Poisson tensor completion, and related outputs.

## Tensor Design

The main yellow taxi continuous-time and balanced seasonal-graph experiments use a 3-way 265-zone tensor:

```text
Pickup x Dropoff x Continuous Time
```

with shape:

```text
265 x 265 x 2160
```

where:

- `265` = pickup TLC zones
- `265` = dropoff TLC zones
- `2160` = hourly time steps from December 1, 2024 through February 28, 2025

The tensor entry is:

```text
X(i, j, t) = number of taxi trips from pickup TLC LocationID i
             to dropoff TLC LocationID j during chronological hour t
```

The 3-way CP model has three factor matrices:

- pickup factor
- dropoff factor
- time factor

Ranks used by the historical baseline comparison:

```text
rank = 12
rank = 48
```

Final optimization settings:

```text
outer-loop iterations = 200
inner-loop factor updates = 600
```

The inner-loop count is `200 x 3 = 600` because this is a 3-way tensor with three factor matrices.

## Baseline Experiment Scripts

Run one rank at a time:

```bash
python scripts/nyc_congestion_pricing_continuous_time_tensor_completion.py \
  --data-dir ~/Downloads \
  --rank 12 \
  --iterations 200 \
  --output-dir outputs/continuous_time_rank12_only
```

```bash
python scripts/nyc_congestion_pricing_continuous_time_tensor_completion.py \
  --data-dir ~/Downloads \
  --rank 48 \
  --iterations 200 \
  --output-dir outputs/continuous_time_rank48_only
```

Run the sequential helper, which launches rank 12 and rank 48 as separate subprocesses and then writes the final comparison:

```bash
python scripts/run_continuous_time_ranks_separately.py \
  --data-dir ~/Downloads
```

## RO-A A-I/A-II Spatial and Temporal Regularization

The regularized continuous-time script is:

```bash
python scripts/nyc_congestion_pricing_continuous_time_tensor_completion.py \
  --data-dir ~/Downloads \
  --rank 12 \
  --iterations 200 \
  --enable-spatial-regularization \
  --enable-temporal-regularization \
  --temporal-lag-order 3 \
  --differencing-lag 24 \
  --temporal-ridge 1.0 \
  --alpha-rec 1.0 \
  --alpha-spatial 1.0 \
  --alpha-temporal 1.0 \
  --output-dir outputs/continuous_time_rank12_spatial_temporal_reweighted
```

Spatial regularization uses a graph Laplacian penalty on the pickup and dropoff factor matrices:

```text
sum_r w_r^T Q_w w_r + v_r^T Q_v v_r
```

Temporal regularization uses a differenced autoregressive penalty on the time factor:

```text
sum_t || Delta_m x_t - sum_k A_k Delta_m x_{t-k} ||_2^2
```

The script logs raw and normalized losses and exports scaled plots:

- `reconstruction_loss_scaled_rank12.png`
- `spatial_regularization_loss_scaled_rank12.png`
- `temporal_regularization_loss_scaled_rank12.png`
- `total_loss_scaled_rank12.png`
- `regularized_reweighted_loss_trace_rank12.csv`

## RO-A A-III Coarse-To-Fine Pipeline

The A-III pipeline is implemented in:

```bash
python scripts/nyc_congestion_pricing_coarse_to_fine_AIII.py \
  --data-dir ~/Downloads \
  --rank 12 \
  --iterations 200 \
  --coarse-unit day \
  --output-dir outputs/continuous_time_rank12_coarse_to_fine_AIII_debug_corrected
```

The pipeline has three stages:

1. Coarse tensor completion on `Pickup x Dropoff x Coarse Time`.
   The coarse unit can be `day` or `week`.
2. Fine tensor completion on the full hourly tensor with spatial and temporal regularization.
   The 3-way fine tensor has three factor matrices, so 200 outer iterations give `200 x 3 = 600` tensor factor updates.
3. Distribution/probability disaggregation using only December 2024 and January 2025.
   It uses OD-specific distributions when enough data exists, then pickup fallback, dropoff fallback, and global fallback with smoothing.

The corrected debug run verifies that disaggregation conserves predicted mass:

```text
coarse predicted February total:       3,193,524.5771270525
final disaggregated February total:    3,193,524.5771270418
observed February total:               3,577,512.0
mass conservation error:              -1.0710209608078003e-08
mass conservation percent error:      -3.353727002694022e-13%
corrected difference:                 -383,987.42287295824
corrected percent difference:         -10.733365055741483%
```

The negative corrected difference is a model result from the coarse February counterfactual, not a distribution mass-loss bug. The disaggregation validation confirms:

- all 70,225 OD pairs receive a probability distribution,
- all 672 February hours are present,
- probability vectors sum to 1 up to numerical precision,
- no NaN, infinity, or negative probabilities/predictions are present,
- disaggregated hourly totals match coarse totals up to floating-point precision.

Key A-III outputs:

- `coarse_tensor.npz`
- `coarse_counterfactual_february.npz`
- `coarse_tensor_completion_loss.png`
- `coarse_tensor_completion_loss_trace.csv`
- `coarse_trained_factors.npz`
- `fine_loss_trace.csv`
- `fine_trained_factors.npz`
- `learned_hourly_proportions.npz`
- `disaggregated_hourly_counterfactual_february.npz`
- `disaggregation_diagnostics.csv`
- `disaggregation_validation_coarse_vs_hourly_sum.png`
- `AIII_final_report.csv`

## Green Taxi Extension

Green taxi data can be processed with the same continuous-time tensor design as the yellow taxi analysis. The green parquet schema is checked before construction; the expected tensor columns are:

- `lpep_pickup_datetime`
- `lpep_dropoff_datetime`
- `PULocationID`
- `DOLocationID`

Run the full green taxi workflow:

```bash
python scripts/nyc_congestion_pricing_green_taxi_analysis.py \
  --data-dir ~/Downloads \
  --rank 12 \
  --iterations 200
```

The script builds the green taxi sparse OD-hour tensor, runs rank-12 baseline tensor completion, runs the rank-12 spatial/temporal reweighted RO-A model, and compares green outputs against the existing yellow taxi results.

Green tensor outputs:

- `outputs/green_taxi_continuous_time_tensor/green_taxi_tensor.npz`
- `outputs/green_taxi_continuous_time_tensor/green_taxi_tensor_summary.csv`
- `outputs/green_taxi_continuous_time_tensor/green_taxi_monthly_summary.csv`
- `outputs/green_taxi_continuous_time_tensor/green_taxi_block_summary.csv`
- `outputs/green_taxi_continuous_time_tensor/green_taxi_schema.csv`

Green baseline outputs:

- `outputs/green_taxi_rank12_baseline/green_final_result_rank12.csv`
- `outputs/green_taxi_rank12_baseline/outer_loop_loss_rank12.png`
- `outputs/green_taxi_rank12_baseline/inner_loop_loss_rank12.png`

Green RO-A A-I/A-II outputs:

- `outputs/green_taxi_rank12_spatial_temporal_reweighted/green_reconstruction_loss_scaled_rank12.png`
- `outputs/green_taxi_rank12_spatial_temporal_reweighted/green_spatial_regularization_loss_scaled_rank12.png`
- `outputs/green_taxi_rank12_spatial_temporal_reweighted/green_temporal_regularization_loss_scaled_rank12.png`
- `outputs/green_taxi_rank12_spatial_temporal_reweighted/green_total_loss_scaled_rank12.png`
- `outputs/green_taxi_rank12_spatial_temporal_reweighted/green_regularized_loss_trace_rank12.csv`

Yellow-vs-green comparison outputs:

- `outputs/yellow_vs_green_comparison/yellow_vs_green_counterfactual_comparison.csv`
- `outputs/yellow_vs_green_comparison/yellow_vs_green_monthly_totals.csv`
- `outputs/yellow_vs_green_comparison/yellow_vs_green_sparsity_summary.csv`
- `outputs/yellow_vs_green_comparison/yellow_vs_green_summary.txt`
- `outputs/yellow_vs_green_comparison/yellow_vs_green_monthly_totals.png`
- `outputs/yellow_vs_green_comparison/yellow_vs_green_predicted_vs_observed_february.png`
- `outputs/yellow_vs_green_comparison/yellow_vs_green_percent_difference.png`

## 20-Zone Sparsity Aggregation

The 20-zone experiment reduces the original 265-zone OD tensor to aggregated pickup and dropoff groups while preserving a separate congestion relief zone group. The mapping is written and validated before tensor construction so CRZ zones are not mixed with non-CRZ zones. These 20-zone runs are aggregated-resolution experiments; they are not 265-zone model results.

Run the aggregation and standard rank-12 tensor completion:

```bash
python sparsity_aggregation/scripts/run_20zone_aggregation_experiment.py \
  --data-dir ~/Downloads \
  --rank 12 \
  --iterations 200
```

Key aggregation outputs:

- `sparsity_aggregation/outputs/aggregated_20zone_tensor/zone_to_20group_mapping.csv`
- `sparsity_aggregation/outputs/aggregated_20zone_tensor/zone_to_20group_validation.csv`
- `sparsity_aggregation/outputs/aggregated_20zone_tensor/aggregated_20zone_tensor.npz`
- `sparsity_aggregation/outputs/aggregated_20zone_tensor/aggregation_sparsity_summary.csv`
- `sparsity_aggregation/outputs/aggregated_20zone_tensor/original_vs_20zone_sparsity.png`
- `sparsity_aggregation/outputs/aggregated_20zone_tensor/tensor_completion_loss_20zone.png`
- `sparsity_aggregation/outputs/aggregated_20zone_tensor/aggregated_20zone_final_result.csv`

## Non-Negative Tensor Completion

The non-negative tensor completion variant uses the 20-zone aggregated tensor and projects factor updates/predictions onto the non-negative orthant so completed trip counts remain feasible. It was evaluated at aggregated 20-zone resolution, not as a full 265-zone experiment.

Run the non-negative completion workflow:

```bash
python sparsity_aggregation/scripts/run_20zone_nonnegative_tensor_completion.py \
  --rank 12 \
  --iterations 200
```

The debug rerun scripts in `sparsity_aggregation/scripts/` compare the standard ALS objective against projected non-negative variants:

- `run_20zone_ntc_rerun_debug.py`
- `run_20zone_ntc_rerun_debug_dense.py`
- `run_20zone_ntc_rerun_debug_fastals.py`

Key non-negative outputs:

- `sparsity_aggregation/outputs/20zone_nonnegative_tensor_completion/ntc_20zone_loss.png`
- `sparsity_aggregation/outputs/20zone_nonnegative_tensor_completion/ntc_20zone_loss_trace.csv`
- `sparsity_aggregation/outputs/20zone_nonnegative_tensor_completion/ntc_20zone_counterfactual_summary.csv`
- `sparsity_aggregation/outputs/20zone_nonnegative_tensor_completion/ntc_20zone_prediction_diagnostics.csv`
- `sparsity_aggregation/outputs/20zone_nonnegative_tensor_completion/standard_vs_ntc_20zone_comparison.csv`

## Poisson Tensor Completion

The Poisson tensor completion variant treats the 20-zone OD-hour entries as count data. It fits non-negative Poisson rates and optimizes the observed-entry negative log-likelihood. It was evaluated at aggregated 20-zone resolution, not as a full 265-zone experiment:

```text
sum_observed lambda_hat - x * log(lambda_hat)
```

Run the Poisson completion workflow:

```bash
python sparsity_aggregation/scripts/run_20zone_poisson_tensor_completion.py \
  --rank 12 \
  --iterations 200
```

Key Poisson outputs:

- `sparsity_aggregation/outputs/20zone_poisson_tensor_completion/poisson_20zone_loss.png`
- `sparsity_aggregation/outputs/20zone_poisson_tensor_completion/poisson_20zone_loss_trace.csv`
- `sparsity_aggregation/outputs/20zone_poisson_tensor_completion/poisson_20zone_counterfactual_summary.csv`
- `sparsity_aggregation/outputs/20zone_poisson_tensor_completion/poisson_20zone_prediction_diagnostics.csv`
- `sparsity_aggregation/outputs/20zone_poisson_tensor_completion/standard_vs_ntc_vs_poisson_20zone_comparison.csv`

## Results

Independent one-rank-at-a-time results are stored in:

- `outputs/continuous_time_rank12_only/`
- `outputs/continuous_time_rank48_only/`
- `outputs/continuous_time_final_comparison/`
- `outputs/continuous_time_rank12_spatial_temporal_reweighted/`
- `outputs/continuous_time_rank12_coarse_to_fine_AIII_debug_corrected/`
- `outputs/green_taxi_continuous_time_tensor/`
- `outputs/green_taxi_rank12_baseline/`
- `outputs/green_taxi_rank12_spatial_temporal_reweighted/`
- `outputs/yellow_vs_green_comparison/`
- `sparsity_aggregation/outputs/aggregated_20zone_tensor/`
- `sparsity_aggregation/outputs/20zone_nonnegative_tensor_completion/`
- `sparsity_aggregation/outputs/20zone_poisson_tensor_completion/`

Resolution coverage:

- Full 265-zone experiments: yellow taxi continuous-time baseline rank 12/rank 48, balanced seasonal-graph rank 12, A-III coarse-to-fine disaggregated output, and green taxi continuous-time baseline/regularized comparisons.
- Aggregated-resolution experiments: 20-zone standard tensor completion, 20-zone non-negative tensor completion, and 20-zone Poisson tensor completion.
- Do not claim that every model has 265-zone results.

Validation terminology:

- Use "held-out 2024 benchmark" when discussing the 2024 holdout evaluation.
- Reserve blinding language for workflows with evidence of analyst-level blinding.

Selected final figures are stored in:

- `figures/continuous_time_rank12_only/outer_loop_loss_rank12.png`
- `figures/continuous_time_rank12_only/inner_loop_loss_rank12.png`
- `figures/continuous_time_rank48_only/outer_loop_loss_rank48.png`
- `figures/continuous_time_rank48_only/inner_loop_loss_rank48.png`
- `figures/continuous_time_final_comparison/rank12_vs_rank48_outer_loop_loss.png`

Final comparison files:

- `outputs/continuous_time_final_comparison/final_comparison.csv`
- `outputs/continuous_time_final_comparison/runtime_summary.csv`
- `outputs/continuous_time_final_comparison/counterfactual_summary.txt`

## Exploratory Models

Earlier repository scripts and outputs include exploratory 24-hour, 672-time-step, and 4-way tensor designs. Those were used during development, but the current final model is the 3-way continuous-time tensor:

```text
Pickup x Dropoff x Continuous Time
265 x 265 x 2160
```

## Data

Download the NYC TLC yellow taxi parquet files separately. The final continuous-time experiment expects:

- `yellow_tripdata_2024-12.parquet`
- `yellow_tripdata_2025-01.parquet`
- `yellow_tripdata_2025-02.parquet`

The green taxi workflow expects matching green taxi parquet files for the same months:

- `green_tripdata_2024-12.parquet`
- `green_tripdata_2025-01.parquet`
- `green_tripdata_2025-02.parquet`

The `.gitignore` excludes raw parquet files, Python caches, matplotlib caches, and temporary smoke-test folders.

## Dependencies

Install the usual scientific Python stack:

```bash
pip install numpy pandas matplotlib pyarrow
```
