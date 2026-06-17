# NYC Congestion Pricing Tensor Analysis

This repository contains scripts and selected results for analyzing New York City yellow taxi trips around the start of NYC congestion pricing. The project now includes the baseline continuous-time tensor completion model and the RO-A extensions:

- A-I spatial regularization over pickup and dropoff latent factors.
- A-II temporal autoregressive regularization over the hourly time factor.
- Loss reweighting/scaling so reconstruction, spatial, temporal, and total losses can be optimized and plotted on comparable scales.
- A-III coarse-to-fine hierarchical forecasting with probability disaggregation.

Raw TLC parquet datasets are not included.

## Repository Structure

- `scripts/`: Python scripts for tensor construction, exploratory models, and the final continuous-time tensor completion experiment.
- `outputs/`: selected CSV summaries, runtime summaries, counterfactual summaries, and optimization traces.
- `figures/`: selected PNG loss curves and comparison figures.

## Tensor Design

The main tensor is a 3-way continuous-time tensor:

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
X(i, j, t) = number of yellow taxi trips from pickup TLC LocationID i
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

## Results

Independent one-rank-at-a-time results are stored in:

- `outputs/continuous_time_rank12_only/`
- `outputs/continuous_time_rank48_only/`
- `outputs/continuous_time_final_comparison/`
- `outputs/continuous_time_rank12_spatial_temporal_reweighted/`
- `outputs/continuous_time_rank12_coarse_to_fine_AIII_debug_corrected/`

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

The `.gitignore` excludes raw parquet files, Python caches, matplotlib caches, and temporary smoke-test folders.

## Dependencies

Install the usual scientific Python stack:

```bash
pip install numpy pandas matplotlib pyarrow
```
