PYTHON ?= python
DATA_DIR ?= data/raw
PAPER_DIR ?= ../paper

.PHONY: install data data-history taxi-zones weather test smoke seasonal audited-baseline aggregation-suite summarize validate publication-validate rolling-tune rolling-select rolling-evaluate graph-tune graph-select graph-evaluate weather-graph-tune weather-graph-select weather-graph-evaluate seasonal-graph-tune seasonal-graph-select seasonal-graph-evaluate rolling-summary zone-robustness policy-results policy-mechanisms spatiotemporal paper-figures

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

data:
	$(PYTHON) scripts/download_tlc_data.py --output-dir $(DATA_DIR)

data-history:
	$(PYTHON) scripts/download_tlc_data.py --output-dir $(DATA_DIR) \
		--taxi-types yellow --start-month 2021-01 --end-month 2025-02

taxi-zones:
	$(PYTHON) scripts/download_taxi_zones.py

weather:
	$(PYTHON) scripts/download_noaa_weather.py

test:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) scripts/nyc_congestion_pricing_continuous_time_tensor_completion.py \
		--data-dir $(DATA_DIR) --rank 12 --iterations 2 \
		--output-dir outputs/_tmp_baseline_audit

seasonal:
	$(PYTHON) scripts/seasonal_placebo_counterfactual.py \
		--data-dir $(DATA_DIR) --output-dir outputs/audited_seasonal_baseline

audited-baseline:
	$(PYTHON) scripts/nyc_congestion_pricing_continuous_time_tensor_completion.py \
		--data-dir $(DATA_DIR) --rank 12 --iterations 200 \
		--forecast-method hour-of-week \
		--output-dir outputs/audited_prepolicy_rank12_hour_of_week

aggregation-suite:
	$(PYTHON) scripts/run_audited_aggregation_suite.py \
		--data-dir $(DATA_DIR) --rank 12 --iterations 200

summarize:
	$(PYTHON) scripts/summarize_audited_results.py --output-root outputs

validate:
	$(PYTHON) scripts/validate_audited_outputs.py --repo-root .

publication-validate:
	$(PYTHON) scripts/validate_publication_results.py --repo-root . --require-265

rolling-tune:
	$(PYTHON) scripts/rolling_tensor_backtest.py \
		--output-dir outputs/audited_rolling_tuning_20zone \
		--target-start 2023-02 --target-end 2023-12 \
		--ranks 4 8 12 16 --spatial-alphas 0 0.001 0.01 0.1 1 \
		--temporal-alphas 0 0.001 0.01 0.1 1 \
		--train-days 35 91 182 365 --seeds 101 --iterations 100

rolling-select:
	$(PYTHON) scripts/select_tensor_backtest_specs.py

rolling-evaluate:
	$(PYTHON) scripts/run_selected_tensor_evaluation.py

graph-tune:
	$(PYTHON) scripts/run_graph_calendar_evaluation.py

graph-select:
	$(PYTHON) scripts/select_graph_calendar_specs.py

graph-evaluate:
	$(PYTHON) scripts/run_graph_calendar_evaluation.py \
		--target-start 2024-02 --target-end 2024-12 \
		--spatial-alphas 0 0.1 1 \
		--output-dir outputs/audited_graph_calendar_evaluation_20zone

weather-graph-tune:
	$(PYTHON) scripts/run_graph_calendar_evaluation.py \
		--weather-csv data/weather/central_park_ghcn_daily.csv \
		--output-dir outputs/audited_weather_graph_calendar_tuning_20zone

weather-graph-select:
	$(PYTHON) scripts/select_graph_calendar_specs.py \
		--tuning-summary outputs/audited_weather_graph_calendar_tuning_20zone/configuration_summary.csv \
		--output-dir outputs/audited_weather_graph_calendar_selection

weather-graph-evaluate:
	$(PYTHON) scripts/run_graph_calendar_evaluation.py \
		--target-start 2024-02 --target-end 2024-12 \
		--spatial-alphas 0 0.1 1 \
		--weather-csv data/weather/central_park_ghcn_daily.csv \
		--output-dir outputs/audited_weather_graph_calendar_evaluation_20zone

seasonal-graph-tune:
	$(PYTHON) scripts/run_seasonal_graph_ensemble.py

seasonal-graph-select:
	$(PYTHON) scripts/select_seasonal_graph_spec.py

seasonal-graph-evaluate:
	$(PYTHON) scripts/run_seasonal_graph_ensemble.py \
		--target-start 2024-02 --target-end 2024-12 \
		--selected-specs outputs/audited_seasonal_graph_selection/selected_specs.csv \
		--output-dir outputs/audited_seasonal_graph_evaluation_20zone

rolling-summary:
	$(PYTHON) scripts/summarize_tensor_evaluation.py

zone-robustness:
	$(PYTHON) scripts/summarize_zone_resolution_robustness.py

policy-results:
	$(PYTHON) scripts/fit_selected_policy_tensor.py

policy-mechanisms:
	$(PYTHON) scripts/analyze_policy_mechanisms.py

spatiotemporal:
	$(PYTHON) scripts/analyze_spatiotemporal_gaps.py

paper-figures:
	install -m 0644 outputs/audited_rolling_paper_results/holdout_monthly_daily_wape.png $(PAPER_DIR)/figures/rolling_holdout_wape.png
	install -m 0644 outputs/audited_rolling_paper_results/holdout_ablation_wape.png $(PAPER_DIR)/figures/holdout_model_comparison.png
	install -m 0644 outputs/audited_selected_policy_tensor/policy_forecasts_with_empirical_intervals.png $(PAPER_DIR)/figures/policy_forecast_intervals.png
	install -m 0644 outputs/audited_spatiotemporal_aiii/taxi_zone_gap_maps.png $(PAPER_DIR)/figures/taxi_zone_gap_maps.png
	install -m 0644 outputs/audited_spatiotemporal_aiii/weekday_hour_gap_heatmap.png $(PAPER_DIR)/figures/weekday_hour_gap_heatmap.png
	install -m 0644 outputs/audited_selected_policy_tensor/seasonal_graph_balanced_multiscale_group_od_gap_heatmap.png $(PAPER_DIR)/figures/balanced_group_od_gap_heatmap.png
