.DEFAULT_GOAL := help
.PHONY: help setup demo format lint types scan test public check

# The tests also cover the older experiment, which needs scipy and matplotlib.
RUN := uv run --locked --extra groundedness

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-8s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Create the environment from uv.lock
	uv sync --locked --extra groundedness

demo: ## Write the page with all recorded answers to work/demo (offline)
	rm -rf work/demo
	uv run --locked judge-bench demo --out work/demo

format: ## Fix the style with Ruff
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Check the style with Ruff
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Check the types with Pyrefly
	$(RUN) pyrefly check

scan: ## Scan for secrets, unsafe code and vulnerable packages
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . -a --gate --no-upload --no-clipboard --format concise

test: ## Run the tests, without a network
	$(RUN) python -m unittest discover -s tests

public: ## Check that no committed file has a key, a private path or a private link
	uv run --locked python scripts/check_public_artifacts.py

check: lint types scan test public ## Run all checks
