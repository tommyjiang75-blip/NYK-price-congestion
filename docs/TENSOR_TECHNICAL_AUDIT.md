# Audit of the original daily CP model

## Source findings before model development

The audited implementation is scripts/rolling_tensor_backtest.py at commit 436fd1c.
It differs from older tensor-completion scripts that included post-policy January records. Those legacy results are excluded.

The squared-error reconstruction includes zero cells through the Gram-matrix identity for the complete tensor norm.
The multiplicative updates match the stated spatial and weekly quadratic penalties before factor normalization.
However, normalize_cp balances all three column norms after each iteration. This preserves reconstruction but generally changes both regularization terms.
Consequently, the complete iteration is not a guaranteed descent step for the stated penalized objective.
The implementation also stops after a fixed iteration count, without a convergence criterion or stored objective history.

Future temporal factors equal their historical weekday means. The representation therefore cannot forecast annual seasonality or trend, even with perfect historical factor recovery.
Weekly smoothing reduces differences between historical factors seven days apart. It does not provide an annual forecasting mechanism.
The original 400-configuration search selects on daily WAPE, although OD accuracy supports the paper's spatial analysis.
The selected regularization improves that selection metric only slightly. It does not establish improved OD prediction.

Counts are divided by their positive-cell 99th percentile within each training window.
This normalization does not use target outcomes. However, unnormalized penalty strengths have no common interpretation across zone resolutions or factor scales.
The graph applies log transformation to aggregated, normalized training counts. Its weights therefore depend on the training scale and window length.
The graph represents mobility connections, not shared geographic borders.

The training runtime excludes initialization and graph construction. Comparisons against baseline runtimes need a consistent timing boundary.
Low parameter count alone does not establish faster training. Iterative fitting and materialized forecast arrays require separate measurement.

The current rolling windows exclude all outcomes on or after each cutoff. The seasonal baseline also uses only available lagged observations.
Calendar features are known in advance. The independent calendar design has a redundant intercept and seven weekday indicators, stabilized by ridge regularization.
The revised design will use six weekday contrasts and an intercept.

The 2024 benchmark is already exposed through previous analyses. The revision protocol records this limitation and freezes improved specifications before re-evaluation.

## Reproduction and numerical diagnostics

The original selected model is rerun with rank 12, spatial weight 0.1, weekly weight 1, and 100 iterations.
The reproduction uses seeds 101, 202, 303, 404, and 505 on all eleven original 2024 targets.
Numerical diagnostics and reproduced metrics are stored separately under outputs/tensor_revision.
All 88 matched rows, including the 55 CP fits and baseline rows, reproduce their archived daily and OD errors exactly.
Original CP's five-seed OD WAPE is 18.4480%. Annual seasonal gives 15.1542%, and the independently rerun balanced ensemble gives 13.7588%.

Across February, June, and October 2023, normalization increases the objective in 5,919 of 6,309 calls.
Complete iterations still decrease the objective in every measured case. The implementation mismatch does not demonstrate empirical divergence.
Increasing original CP from 100 to 1,500 iterations reduces three-target OD WAPE from 13.13% to 12.25%.
Post-fit calendar regression gives 14.70% and 13.58% at those budgets. A different extrapolation rule alone is not sufficient on these targets.
Original CP's seed-specific eleven-target OD WAPE ranges from 17.90% to 20.11%.

## Selected formulation and measured outcomes

The selected model estimates a CP factorization of calendar coefficients, with temporal factors constrained to equal known calendar features times learned coefficients.
It uses rank 32, a weighted squared loss, calendar shrinkage, and weak spatial and weekly penalties.
The weights depend only on historical OD means. Factor ridge prevents unpenalized extreme rescaling.
The optimizer evaluates exact sufficient statistics and analytic gradients. It balances factor norms only before optimization.
Finite-difference tests validate the gradients, including weighted and annual-prior objectives.

The final 24-configuration comparison uses only 2023 outcomes. Earlier exploratory stages also use 2023 data exclusively.
The selected source and results hashes were frozen before evaluating the revised model on 2024 or February 2025.
The model does not use the annual-lag variants, which performed worse during development.

The new model attains 14.9101% OD WAPE and 11.4249% daily WAPE on eleven 2024 targets.
Its seed-specific OD errors range from 14.8973% to 14.9214%.
It remains less accurate than the balanced ensemble. Retuned full calendar ridge attains 14.8624% OD WAPE.
The tensor model stores 1,760 coefficients rather than the matched calendar control's 6,000, a 70.67% reduction.
Removing calendar shrinkage raises OD WAPE to 16.00%. Removing spatial smoothing slightly improves it to 14.89%.
The experiments therefore support compression and improvement over original CP, not superior accuracy or a general graph benefit.

The 2,000-iteration budget does not satisfy the strict optimizer tolerance.
Increasing it to 10,000 on three development targets reduces OD WAPE by 0.04 percentage points, at about five times the runtime.
This is a finite-budget solution. No global optimality or stationarity guarantee is claimed.

At 20 zones, fitting takes 3.60 seconds, versus 2.34 for original CP and 0.05 for the ensemble.
At 265 zones, the respective times are 66.45, 57.07, and 1.89 seconds.
Peak process memory also does not show a general advantage. Parameter compression must not be described as universal computational superiority.

## Counterfactual interpretation

The frozen model predicts 2,973,545 February trips, compared with 3,577,512 observed.
The gap is 603,967 trips, or 20.31% relative to forecast. Historical aggregate calibration reduces the gap to 375,460.
Lower-coverage trips account for 2.16% of non-airport rides, versus 1.37% predicted.
Their share gap exceeds all eleven historical gaps at each of the three geographic radii.
Historical calibration reduces their count gap from 34,603 to 26,297 trips without reversing its sign.

The new distance-stratified forecasts imply a short-to-long ratio 2.32% below forecast, within historical variability.
The earlier 10.15% seasonal-model finding does not persist across methods and is not retained as a principal result.
Subgroup prediction bias and the absence of an untreated control limit causal attribution.

## Additional audit correction

Full-2023 hyperparameter selection exceeds the December 5 cutoff for a January 2024 target.
Those initial January calculations remain labeled exploratory and are excluded from reported benchmark averages.
The corrected nested January audit selects only on February through November 2023. It selects the same model and gives 13.35% OD WAPE.
