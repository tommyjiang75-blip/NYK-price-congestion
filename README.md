# NYC Congestion Pricing Tensor Analysis

This repository contains scripts and selected results for analyzing New York City yellow taxi trips around the start of NYC congestion pricing. The current final model is a continuous-time nonnegative CP tensor completion model for estimating February 2025 counterfactual traffic without congestion pricing.

Raw TLC parquet datasets are not included.

## Repository Structure

- `scripts/`: Python scripts for tensor construction, exploratory models, and the final continuous-time tensor completion experiment.
- `outputs/`: selected CSV summaries, runtime summaries, counterfactual summaries, and optimization traces.
- `figures/`: selected PNG loss curves and comparison figures.

## Final Model

The final tensor is a 3-way continuous-time tensor:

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

Final ranks tested:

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

## Final Experiment Scripts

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

## Final Results

Independent one-rank-at-a-time results are stored in:

- `outputs/continuous_time_rank12_only/`
- `outputs/continuous_time_rank48_only/`
- `outputs/continuous_time_final_comparison/`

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
