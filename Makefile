# Verification commands only: nothing here calls a paid API.
# The pilot and full run were run once by the project (see README.md).

PYTHON ?= python3
DEMO_DIR := /tmp/comp440_demo

.PHONY: help setup test demo score analysis

help:
	@echo "make setup   install the Python packages (requirements.txt)"
	@echo "make test    run the test suite (grader, description cleaning, input prep, caps)"
	@echo "make demo    run the whole ask-and-grade step on 6 example people with a"
	@echo "             fake model: no API key, no cost, output in $(DEMO_DIR)"
	@echo "make score   recompute the grader error rate from the hand-check sheets"
	@echo "make analysis  redo the statistics and figures from the saved results"
	@echo "             (no API calls, about a minute; output in results/full_analysis/)"

setup:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest

demo:
	rm -rf $(DEMO_DIR)
	$(PYTHON) -m llm_eval.run_eval --people tests/fixtures/example_people.csv \
		--provider mock --model mock --cache $(DEMO_DIR)/cache.sqlite --out $(DEMO_DIR)
	@echo "Demo output: $(DEMO_DIR)/responses.csv, summary.json, handcheck_*.csv"

score:
	$(PYTHON) -m llm_eval.score_handcheck results/pilot_sonnet_2048

analysis:
	$(PYTHON) analysis/full_analysis.py
