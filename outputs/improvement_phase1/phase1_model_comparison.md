# Phase 1 Model Comparison

Lower is better for all metrics.

| Fold | Model | Daily WAPE | Pickup WAPE | Dropoff WAPE | OD WAPE | Poisson deviance |
|---|---:|---:|---:|---:|---:|---:|
| backtest_december_2024 | weekday_mean | 18.184 | 5.043 | 3.936 | 11.498 | 0.172 |
| backtest_december_2024 | balanced_seasonal_graph | 4077.620 | 4077.620 | 4077.621 | 4120.823 | 5.961 |
| backtest_january_2025 | weekday_mean | 11.295 | 10.003 | 9.370 | 13.566 | 0.161 |
| backtest_january_2025 | balanced_seasonal_graph | 2109.179 | 2109.182 | 2109.182 | 2185.186 | 3.173 |
| average | weekday_mean | 14.739 | 7.523 | 6.653 | 12.532 | 0.166 |
| average | balanced_seasonal_graph | 3093.399 | 3093.401 | 3093.401 | 3153.004 | 4.567 |
| std | weekday_mean | 4.871 | 3.507 | 3.842 | 1.462 | 0.007 |
| std | balanced_seasonal_graph | 1391.898 | 1391.896 | 1391.897 | 1368.702 | 1.971 |

Fold wins:

| Metric | Weekday mean | Balanced seasonal-graph |
|---|---:|---:|
| Daily WAPE | 2 / 2 | 0 / 2 |
| Pickup WAPE | 2 / 2 | 0 / 2 |
| Dropoff WAPE | 2 / 2 | 0 / 2 |
| OD WAPE | 2 / 2 | 0 / 2 |
| Poisson deviance | 2 / 2 | 0 / 2 |

Interpretation:

Weekday mean achieves the lowest Poisson deviance in this Phase 1 comparison. The balanced seasonal-graph model should be described as improving selected spatial forecasting metrics, not as globally dominant across the reported metrics.
