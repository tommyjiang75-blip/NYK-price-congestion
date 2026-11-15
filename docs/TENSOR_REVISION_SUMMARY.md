# Changes and supported conclusions

## Model

The principal model is now CP regression on calendar coefficients. Learned temporal factors equal known calendar features times shared coefficients.
Future dates use the same fitted relation, without target outcomes or realized future weather.
The objective includes a weighted squared loss, calendar shrinkage, spatial and weekly penalties, and factor ridge.
Exact sufficient statistics avoid reconstructing every training day during each optimizer evaluation.

The original CP implementation remains unchanged. Its repeated normalization changes the penalty terms, although complete diagnostic iterations still decrease the objective.
Its fixed 100-iteration budget and weekday-only extrapolation also restrict its performance.
The new optimizer uses analytic gradients and no normalization during optimization.

## Evidence

The original results reproduce exactly. The selected new model uses only 2023 development outcomes and is frozen before later evaluation.

| Forecast | 2024 daily WAPE | 2024 OD WAPE |
|---|---:|---:|
| Original regularized CP | 12.88% | 18.45% |
| Proposed calendar CP | 11.42% | 14.91% |
| Retuned full calendar regression | 11.45% | 14.86% |
| Balanced calendar-seasonal ensemble | 10.70% | 13.76% |
| Annual seasonal | 9.88% | 15.15% |

The new model stores 1,760 coefficients instead of the matched calendar regression's 6,000, a 70.67% reduction.
Removing calendar shrinkage increases OD WAPE to 16.00%. Removing spatial regularization slightly improves it to 14.89%.
The spatial penalty is therefore not a demonstrated source of forecasting improvement.
Three seeds give mean OD WAPE between 14.90% and 14.92%.

At 20 zones, the new model takes 3.60 seconds to fit. Original CP takes 2.34 seconds and the ensemble takes 0.05 seconds.
At 265 zones, the respective times are 66.45, 57.07, and 1.89 seconds.
Model storage is compressed, but this implementation does not provide a general runtime or memory advantage.

The optimizer reaches its 2,000-iteration budget before strict convergence.
On three development targets, a 10,000-iteration budget improves OD WAPE by 0.04 percentage points at about five times the runtime.
The paper reports finite-budget results and makes no global-optimality claim.

## Policy results

The frozen model predicts 2,973,545 February trips, compared with 3,577,512 observed.
The gap is 603,967 trips, or 20.31% relative to forecast volume. Historical aggregate calibration reduces it to 375,460 trips.

Trips involving lower subway coverage account for 2.16% of non-airport rides, versus 1.37% predicted.
The share gap is 0.79 percentage points, above all eleven historical differences.
The same direction remains at 400- and 1,200-metre radii.
Historical subgroup calibration reduces the count gap from 34,603 to 26,297 trips without reversing its sign.

Lower-to-higher trips remain difficult to predict. Their monthly count WAPE is 30.55%, compared with 39.51% for the earlier ensemble.
For all lower-coverage trips, rolling calibration reduces five-target monthly WAPE from 19.88% to 8.28%.

Distance-stratified tensor forecasts give a short-to-long relative-growth ratio 2.32% below forecast, within historical variability.
The previous 10.15% seasonal-model effect is not retained as a principal finding.
The paper does not identify passenger transfers between modes or separate congestion pricing from concurrent dispatch changes.

## Manuscript

The paper now develops one tensor model from the counterfactual OD problem, then evaluates its components before discussing policy results.
Other forecasting methods are comparisons, not parallel methodological contributions.
The main result is compression with nearly the accuracy of retuned calendar regression, alongside a substantial improvement over original CP.
The full baseline comparison, including the stronger ensemble, remains in the results. The abstract focuses on the model and its measured improvements.
The submission retains the official format, named authors, corresponding author, and an abstract under 100 words.
Detailed diagnostics appear in the extended manuscript, which shares the main text rather than duplicating it.

The Fisher Markets reference informs the progression from problem to formulation, algorithm, and evidence. Its technical claims and wording are not borrowed.
Language and figure reviews remove unsupported emphasis and make each comparison traceable to the experiment artifacts.
