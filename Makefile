IMAGE := vibema:latest
RUN   := docker run --rm -v $(CURDIR):/app -w /app $(IMAGE)
RUN_IT := docker run --rm -it -v $(CURDIR):/app -w /app $(IMAGE)

.PHONY: help build generate pipeline forecast all test shell clean nuke

help:
	@echo "Targets:"
	@echo "  build      Build the Docker image (cached on Dockerfile + pyproject.toml)"
	@echo "  generate   Phase 1: synthetic data -> data/*.parquet + _generator_params.json"
	@echo "  pipeline   Phase 2: ETL -> DuckDB; runs analytics queries"
	@echo "  forecast   Phase 3: per-SKU OLS + bootstrap -> outputs/*"
	@echo "  all        generate + pipeline + forecast"
	@echo "  test       Run pytest inside the container"
	@echo "  shell      Open an interactive bash shell in the container"
	@echo "  clean      Remove generated data and outputs"
	@echo "  nuke       clean + remove the Docker image"

# Sentinel keeps the image build out of the critical path when nothing changed.
.docker-build: Dockerfile pyproject.toml
	docker build -t $(IMAGE) .
	@touch .docker-build

build: .docker-build

generate: .docker-build
	$(RUN) python -m src.generate

pipeline: .docker-build
	$(RUN) python -m src.pipeline

forecast: .docker-build
	$(RUN) python -m src.forecast

all: generate pipeline forecast

test: .docker-build
	$(RUN) pytest -q

shell: .docker-build
	$(RUN_IT) /bin/bash

clean:
	rm -rf data/*.parquet data/*.duckdb data/_generator_params.json \
	       outputs/*.png outputs/*.csv

nuke: clean
	-docker image rm $(IMAGE)
	rm -f .docker-build
