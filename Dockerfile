# syntax=docker/dockerfile:1
# Base image and uv are pinned by digest so the build is byte-for-byte reproducible.
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_FROZEN=1 \
    OMP_NUM_THREADS=4 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    PATH="/app/.venv/bin:${PATH}"

# LightGBM's wheel needs the OpenMP runtime, which slim images do not ship.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.7@sha256:ba4857bf2a068e9bc0e64eed8563b065908a4cd6bfb66b531a9c424c8e25e142 /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first (cached layer), project code second.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY config ./config
COPY data ./data
RUN uv sync --frozen --no-dev

# ---- runtime image: what `make run` executes ---------------------------------------
FROM base AS runtime
RUN useradd --create-home --uid 10001 app && mkdir -p /app/reports && chown app /app/reports
USER app
ENTRYPOINT ["bondval"]
CMD ["run", "--data", "data/sample", "--out", "reports"]

# ---- test image: adds QuantLib / MAPIE oracles and the test suite -------------------
FROM base AS test
RUN uv sync --frozen
COPY tests ./tests
COPY SUBMISSION.md README.md ./
COPY Dockerfile Makefile ./
ENTRYPOINT ["pytest"]
