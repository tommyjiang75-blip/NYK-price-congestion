# NYC Taxi Forecasting Improvement Plan - Phase 3 Summary

## Scope

- Forecasting model framework unchanged.
- Phase 4 count-aware models were not implemented.
- Original benchmark result files were not modified.
- Only the spatial graph supplied to the existing graph regularizer was changed.

## Commands Executed

- `python scripts/run_improvement_phase3_graph_evaluation.py --data-dir /Users/tommy/Downloads --output-dir outputs/improvement_phase3 --iterations 200 --rank 12 --resume`

Total Phase 3 script runtime: `5919.298` seconds

## Comparison Table

| graph_type                 | graph_id             |   number_of_edges |   average_degree |   connected_components |   daily_wape |   pickup_wape |   dropoff_wape |      od_wape |   poisson_deviance |
|:---------------------------|:---------------------|------------------:|-----------------:|-----------------------:|-------------:|--------------:|---------------:|-------------:|-------------------:|
| No Graph Baseline          | no_graph             |                 0 |         0.000000 |                    265 | 54512.998384 |  54512.998384 |   54512.998384 | 54512.998384 |          82.211383 |
| Current Mobility Graph     | current_mobility     |             22252 |       167.939623 |                      4 |  3271.849357 |   3271.849357 |    3271.849357 |  3318.429443 |           5.135668 |
| k-Nearest Neighbor Graph   | knn_k3               |               755 |         5.698113 |                      4 |  5561.069123 |   5561.069123 |    5561.069123 |  5565.790655 |           8.448013 |
| k-Nearest Neighbor Graph   | knn_k5               |              1224 |         9.237736 |                      4 |  6611.073493 |   6611.073493 |    6611.073493 |  6615.818736 |          10.041888 |
| k-Nearest Neighbor Graph   | knn_k10              |              2365 |        17.849057 |                      4 |  5413.419808 |   5413.419808 |    5413.419808 |  5422.319973 |           8.271322 |
| Threshold Graph            | threshold_10         |             10106 |        76.271698 |                     13 |  3438.263107 |   3438.265273 |    3438.269589 |  3464.315817 |           5.427907 |
| Threshold Graph            | threshold_50         |              4270 |        32.226415 |                     39 |  5262.169604 |   5262.195780 |    5262.231950 |  5268.663846 |           7.993532 |
| Threshold Graph            | threshold_100        |              3091 |        23.328302 |                     55 |  4187.500389 |   4187.771982 |    4187.858912 |  4195.331923 |           6.383457 |
| Geographic Adjacency Graph | geographic_adjacency |                 0 |         0.000000 |                    265 |   nan        |    nan        |     nan        |   nan        |         nan        |

## Unavailable Graphs

- `geographic_adjacency`: No --geo-path was supplied and no local taxi-zone geometry file was found.

## Interpretation

1. Adding a graph improves over no graph if its metric is lower. The best graph by Poisson deviance is `current_mobility` (5.135668) versus no graph (82.211383).
2. The current mobility graph has 22252 edges, density 0.636, and average degree 167.940.
3. The best sparse graph by Poisson deviance is `threshold_10` (5.427907).
4. Geographic adjacency could not be evaluated because no local taxi-zone geometry file/dependencies were available.

## Recommended Graph Structure

`current_mobility` based on lowest Poisson deviance in the completed Phase 3 comparison.
