PYTHON := .venv/bin/python
ARGS ?=

.DEFAULT_GOAL := help
.PHONY: help install run test lint format bench onnx sample gif docker

help: ## Show this help
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-9s %s\n", $$1, $$2}'

install: ## Check system packages, create .venv and install everything
	./scripts/setup_ubuntu.sh

run: ## Start the server; e.g. make run ARGS="--source samples/pedestrians.avi --port 8080"
	$(PYTHON) -m visionflow $(ARGS)

test: ## Run the test suite
	$(PYTHON) -m pytest

lint: ## Ruff and mypy
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m mypy

format: ## Apply formatting and safe fixes
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

onnx: ## Export the YOLO weights to ONNX
	$(PYTHON) scripts/export_onnx.py $(ARGS)

bench: ## Measure this machine; updates docs/benchmarks.json and README.md
	$(PYTHON) scripts/benchmark.py $(ARGS)

sample: ## Download a real sample clip (or render a synthetic one when offline)
	$(PYTHON) scripts/download_sample.py $(ARGS)

gif: ## Render docs/assets/demo.gif
	$(PYTHON) scripts/generate_demo_gif.py $(ARGS)

docker: ## Build and run the container on http://localhost:8000 (needs no Compose plugin)
	docker build -t visionflow-analytics .
	docker run --rm --init -p 127.0.0.1:8000:8000 -v visionflow-data:/app/data visionflow-analytics $(ARGS)
