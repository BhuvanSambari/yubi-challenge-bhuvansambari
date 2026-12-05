IMAGE ?= yubi-bondval
SEED ?=
# Your own market: make run DATA=/path/to/folder (bonds.csv, trades.csv, gov_curve.csv, ratings.csv)
DATA ?=
# Extra flags for `docker build`, e.g. DOCKER_BUILD_FLAGS=--network=host
DOCKER_BUILD_FLAGS ?=
# The container needs no network at run time; it only writes into ./reports.
# Paths are quoted so folders with spaces work (e.g. a clone in "~/Yubi Eval" or DATA="my data").
RUN_FLAGS = --rm --network none --user $(shell id -u):$(shell id -g) -v "$(CURDIR)/reports:/app/reports"
DATA_ARGS = $(if $(SEED),--seed $(SEED),$(if $(DATA),--data /input,--data data/sample))
DATA_MOUNT = $(if $(DATA),-v "$$(cd "$(DATA)" && pwd):/input:ro",)
CHECK_DATA = $(if $(DATA),test -d "$(DATA)" || { echo "input error: DATA folder not found: $(DATA)"; exit 2; },true)
LOCAL_DATA_ARGS = $(if $(SEED),--seed $(SEED),--data "$(if $(DATA),$(DATA),data/sample)")

.PHONY: run test full stress benchmark build build-test local-run local-test lint sample golden

## One command: build the image and run the end-to-end evaluation on sample data.
run: build
	@$(CHECK_DATA)
	mkdir -p reports
	docker run $(RUN_FLAGS) $(DATA_MOUNT) $(IMAGE) run --out reports $(DATA_ARGS)

## Full test suite (unit, property, oracle, statistical, end-to-end) inside Docker.
test: build-test
	docker run --rm --network none $(IMAGE)-test

## Multi-seed + sealed worlds + stress scenarios (slower; results committed under reports/full).
full: build
	mkdir -p reports
	docker run $(RUN_FLAGS) $(IMAGE) full --out reports/full

## Our design vs alternative algorithms (ablation + CQR, Gaussian, plain conformal) on 6 unseen worlds.
benchmark: build
	mkdir -p reports
	docker run $(RUN_FLAGS) $(IMAGE) benchmark --out reports/benchmark

## Stress scenarios only.
stress: build
	mkdir -p reports
	docker run $(RUN_FLAGS) $(IMAGE) stress --out reports/stress $(if $(SEED),--seed $(SEED),)

build:
	docker build $(DOCKER_BUILD_FLAGS) -t $(IMAGE) .

build-test:
	docker build $(DOCKER_BUILD_FLAGS) -f Dockerfile.test -t $(IMAGE)-test .

# ---- without Docker (uses uv and the same lockfile) ---------------------------------
local-run:
	uv run bondval run --out reports $(LOCAL_DATA_ARGS)

local-test:
	uv run pytest

lint:
	uv run ruff check .

## Regenerate the committed sample dataset (seed 2026; seed 42 is the development world and is never reported).
sample:
	uv run bondval simulate --seed 2026 --out data/sample

## Regenerate QuantLib golden fixtures used by the parity tests.
golden:
	uv run python scripts/make_golden.py
