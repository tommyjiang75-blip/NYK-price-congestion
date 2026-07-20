PYTHON ?= python
DATA_DIR ?= data/raw

.PHONY: install data data-history test smoke seasonal audited-baseline aggregation-suite summarize validate

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

data:
	$(PYTHON) scripts/download_tlc_data.py --output-dir $(DATA_DIR)

data-history:
	$(PYTHON) scripts/download_tlc_data.py --output-dir $(DATA_DIR) \
		--taxi-types yellow --start-month 2023-01 --end-month 2024-11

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
