NYC Taxi Forecasting Improvement Plan - Phase 1 Summary

Scope:
  Reporting-only update. Forecasting model definitions and training code were not changed.
  Weekday mean was added as a baseline and evaluated on the same rolling validation folds.
  Balanced seasonal-graph metrics are reused from cached Phase 1 evaluation outputs.

Metrics:
  WAPE values are percentages; lower is better.
  Poisson deviance is mean Poisson deviance per OD-hour tensor entry; lower is better.

Fold-level comparison:
                  fold target_month  weekday_mean_daily_wape  balanced_seasonal_graph_daily_wape daily_wape_winner  weekday_mean_pickup_wape  balanced_seasonal_graph_pickup_wape pickup_wape_winner  weekday_mean_dropoff_wape  balanced_seasonal_graph_dropoff_wape dropoff_wape_winner  weekday_mean_od_wape  balanced_seasonal_graph_od_wape od_wape_winner  weekday_mean_poisson_deviance  balanced_seasonal_graph_poisson_deviance poisson_deviance_winner
backtest_december_2024      2024-12                18.183731                         4077.619786      weekday_mean                  5.043206                          4077.620119       weekday_mean                   3.935858                           4077.620952        weekday_mean             11.498019                      4120.823065   weekday_mean                       0.171573                                  5.960601            weekday_mean
 backtest_january_2025      2025-01                11.294540                         2109.178728      weekday_mean                 10.002775                          2109.182086       weekday_mean                   9.369719                           2109.181570        weekday_mean             13.565595                      2185.185704   weekday_mean                       0.161012                                  3.172568            weekday_mean

Average and standard deviation:
                  model statistic  daily_wape  pickup_wape  dropoff_wape     od_wape  poisson_deviance
           weekday_mean   average   14.739135     7.522990      6.652788   12.531807          0.166292
           weekday_mean       std    4.871394     3.506945      3.842319    1.461997          0.007468
balanced_seasonal_graph   average 3093.399257  3093.401103   3093.401261 3153.004384          4.566585
balanced_seasonal_graph       std 1391.898020  1391.895882   1391.896835 1368.702303          1.971437

Fold win counts:
          metric                   model  fold_wins  folds
      daily_wape            weekday_mean          2      2
      daily_wape balanced_seasonal_graph          0      2
     pickup_wape            weekday_mean          2      2
     pickup_wape balanced_seasonal_graph          0      2
    dropoff_wape            weekday_mean          2      2
    dropoff_wape balanced_seasonal_graph          0      2
         od_wape            weekday_mean          2      2
         od_wape balanced_seasonal_graph          0      2
poisson_deviance            weekday_mean          2      2
poisson_deviance balanced_seasonal_graph          0      2

Interpretation:
  Weekday mean achieves the lowest Poisson deviance on both validation folds and has the best average Poisson deviance.
  Weekday mean also wins the aggregate/count WAPE metrics in this Phase 1 comparison.
  Balanced seasonal-graph should be described as improving selected spatial forecasting metrics, not as globally dominant across metrics.
