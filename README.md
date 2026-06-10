# NYC Congestion Pricing Tensor Analysis

This repository contains scripts and results for analyzing New York City yellow taxi trips around the start of NYC congestion pricing. The project builds pickup-dropoff-time tensors, separates trips by exposure to the Congestion Relief Zone (CRZ), and estimates February 2025 counterfactual traffic without congestion pricing using nonnegative CP tensor factorization.

## Repository Structure

- `scripts/`: main Python scripts for tensor construction, backtesting, and 672-time-step tensor completion.
- `outputs/`: CSV tables, summaries, validation reports, optimization traces, and compressed model/result artifacts.
- `figures/`: final PNG figures, including block summaries, validation plots, impact plots, and optimization loss curves.

Raw TLC parquet datasets are not included.

## Tensor Definition

The base monthly tensor is:

```text
X(i, j, h) = number of yellow taxi trips from pickup TLC LocationID i
             to dropoff TLC LocationID j during pickup hour h
```

where:

- `i`: pickup TLC LocationID, 1 through 265
- `j`: dropoff TLC LocationID, 1 through 265
- `h`: pickup hour of day, 0 through 23

The 672-time-step model uses:

```text
X(i, j, t) = number of yellow taxi trips from pickup TLC LocationID i
             to dropoff TLC LocationID j during chronological hour t
```

where `t` covers the first 28 days of each month:

```text
28 days x 24 hours = 672 chronological time steps
```

Each monthly 672-time tensor has shape:

```text
265 x 265 x 672
```

## Congestion Pricing Region

The congestion pricing region is represented using TLC taxi zones inside the Manhattan Congestion Relief Zone. Trips are grouped into four tensor blocks:

- `A`: Inside CRZ pickup -> Inside CRZ dropoff
- `B`: Outside CRZ pickup -> Inside CRZ dropoff
- `C`: Inside CRZ pickup -> Outside CRZ dropoff
- `D`: Outside CRZ pickup -> Outside CRZ dropoff

The CRZ zone list is embedded in the scripts and exported in `outputs/nyc_congestion_pricing_tensor_outputs/crz_taxi_zones.csv`.

## CP Model

The main counterfactual model is a nonnegative CP factorization of a 4-way tensor:

```text
pickup x dropoff x time x month
```

Project CP rank:

```text
rank = 12
```

Both counterfactual scripts default to rank 12 in this repository.

## How To Run

Install the usual scientific Python stack:

```bash
pip install numpy pandas matplotlib pyarrow
```

Download the relevant NYC TLC yellow taxi parquet files separately. The scripts look in `--data-dir`, the current directory, the script directory, and `~/Downloads`.

Run the tensor summary analysis:

```bash
python scripts/nyc_congestion_pricing_tensor_analysis.py \
  --data-dir ~/Downloads \
  --output-dir outputs/nyc_congestion_pricing_tensor_outputs
```

Run the 24-hour backtest and February 2025 counterfactual:

```bash
python scripts/nyc_congestion_pricing_backtest_and_counterfactual.py \
  --data-dir ~/Downloads \
  --output-dir outputs/nyc_congestion_pricing_backtest_outputs \
  --rank 12
```

Run the 672-chronological-hour tensor completion model:

```bash
python scripts/nyc_congestion_pricing_tensor_completion_672time.py \
  --data-dir ~/Downloads \
  --output-dir outputs/nyc_congestion_pricing_tensor_completion_672time_outputs \
  --rank 12
```

## Main Results

From the tensor summary outputs:

- Block `A` (`Inside -> Inside`) contains the most analyzed traffic: 4,530,453 trips.
- Block `D` (`Outside -> Outside`) is the sparsest block, with 91.93% zero entries.
- Blocks `A`, `B`, and `C` are directly CRZ-exposed because at least one endpoint is inside the CRZ.

From the 24-hour rank-12 backtest:

- December 2024 total absolute percentage error: 3.56%.
- January 2025 total absolute percentage error: 5.76%.
- Validation passed, so the February 2025 counterfactual was run.

February 2025 counterfactual, 24-hour model:

- Predicted February trips without congestion pricing: 3,319,559.
- Observed February trips with congestion pricing: 3,577,512.
- Estimated impact, predicted minus observed: -257,953 trips.
- Estimated percent reduction: -7.77%.

The 672-time-step outputs include first-28-day monthly summaries, backtest metrics, time-step errors, February block/time/zone impacts, runtime summaries, and optimization traces.
