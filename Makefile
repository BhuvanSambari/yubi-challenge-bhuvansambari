IMAGE ?= yubi-bondval
SEED ?=
# Extra flags for `docker build`, e.g. DOCKER_BUILD_FLAGS=--network=host
DOCKER_BUILD_FLAGS ?=
# The container needs no network at run time; it only writes into ./reports.
RUN_FLAGS = --rm --network none --user $(shell id -u):$(shell id -g) -v $(CURDIR)/reports:/app/reports
DATA_ARGS = $(if $(SEED),--seed $(SEED),--data data/sample)

.PHONY: run test full stress build build-test local-run local-test lint sample golden

## One command: build the image and run the end-to-end evaluation on sample data.
run: build
	mkdir -p reports
	docker run $(RUN_FLAGS) $(IMAGE) run --out reports $(DATA_ARGS)

## Full test suite (unit, property, oracle, statistical, end-to-end) inside Docker.
test: build-test
	docker run --rm --network none $(IMAGE)-test

## Multi-seed + sealed worlds + stress scenarios (slower; results committed under reports/full).
full: build
	mkdir -p reports
	docker run $(RUN_FLAGS) $(IMAGE) full --out reports/full

## Stress scenarios only.
stress: build
	mkdir -p reports
	docker run $(RUN_FLAGS) $(IMAGE) stress --out reports/stress $(if $(SEED),--seed $(SEED),)

build:
	docker build $(DOCKER_BUILD_FLAGS) --target runtime -t $(IMAGE) .

build-test:
	docker build $(DOCKER_BUILD_FLAGS) --target test -t $(IMAGE)-test .

# ---- without Docker (uses uv and the same lockfile) ---------------------------------
local-run:
	uv run bondval run --out reports $(DATA_ARGS)

local-test:
	uv run pytest

lint:
	uv run ruff check .

## Regenerate the committed sample dataset (seed 42).
sample:
	uv run bondval simulate --seed 42 --out data/sample

## Regenerate QuantLib golden fixtures used by the parity tests.
golden:
	uv run python scripts/make_golden.py
