# Local-first Makefile. Every target must work with $0 cloud spend.
# Requires `make`; on Windows use Git Bash or run the equivalent
# `python -m qcommerce.cli <cmd>` lines shown in each recipe.

PY ?= python
ARGS ?=
PKG = qcommerce

.PHONY: help install dev lint typecheck test test-fast data audit baseline train reconcile \
        route benchmark simulate report up down docker-build docker-build-batch run-all clean all

help:
	@echo "install      pip install -e .[dev]"
	@echo "data         download public datasets (needs KAGGLE_USERNAME/KEY in .env)"
	@echo "audit        data-quality audit -> out/audit.json"
	@echo "baseline     seasonal-naive floor + metrics"
	@echo "train        LightGBM quantile backtest (add DEEP=1 for the torch model)"
	@echo "reconcile    hierarchical reconciliation + coherence report"
	@echo "route        solve Solomon + pilot-city instances"
	@echo "benchmark    optimality gap vs published best-known solutions"
	@echo "simulate     counterfactual baseline vs treatment + ablations"
	@echo "report       render out/savings.json and the savings page"
	@echo "up / down    docker compose api + batch + minio + redis"

install:
	$(PY) -m pip install -e ".[dev]"

dev: lint typecheck test

lint:
	$(PY) -m ruff check src tests scripts

typecheck:
	$(PY) -m mypy src/qcommerce

test:
	$(PY) -m pytest -q

test-fast:
	$(PY) -m pytest -q -m "not slow and not network" --no-cov

data:
	bash scripts/download.sh

audit:
	$(PY) -m $(PKG).cli audit $(ARGS)

baseline:
	$(PY) -m $(PKG).cli backtest --model naive $(ARGS)

train:
	$(PY) -m $(PKG).cli backtest --model gbm $(ARGS)

reconcile:
	$(PY) -m $(PKG).cli reconcile $(ARGS)

route:
	$(PY) -m $(PKG).cli route $(ARGS)

benchmark:
	$(PY) -m $(PKG).cli benchmark $(ARGS)

simulate:
	$(PY) -m $(PKG).cli simulate $(ARGS)

report:
	$(PY) -m $(PKG).cli report $(ARGS)

run-all:
	$(PY) -m $(PKG).cli run-all $(ARGS)

docker-build:
	docker build -t qcommerce:local --target base .

docker-build-batch:
	docker build -t qcommerce:batch --target batch \
	  --build-arg INSTALL_DEEP=1 --build-arg INSTALL_GEO=1 .

up:
	docker compose up -d api minio redis

down:
	docker compose down

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov out/.tmp
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
