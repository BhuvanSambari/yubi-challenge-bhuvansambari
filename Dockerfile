# Base image and uv are pinned by digest so the build is byte-for-byte reproducible.
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_FROZEN=1 \
    UV_NO_CACHE=1 \
    OMP_NUM_THREADS=4 \
    PATH="/app/.venv/bin:${PATH}"

# LightGBM's wheel needs the OpenMP runtime, which slim images do not ship.
# Prefer the exact version the results were produced with; fall back to the release's current
# build only if Debian has retired it (a hard pin would otherwise break the build). Retries guard
# against a flaky mirror; the installed version is printed for the build log.
RUN apt-get -o Acquire::Retries=3 update \
    && (apt-get -o Acquire::Retries=3 install -y --no-install-recommends libgomp1=14.2.0-19 \
        || apt-get -o Acquire::Retries=3 install -y --no-install-recommends libgomp1) \
    && dpkg-query -W libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.7@sha256:ba4857bf2a068e9bc0e64eed8563b065908a4cd6bfb66b531a9c424c8e25e142 /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first (cached layer), project code second.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src ./src
COPY config ./config
COPY data ./data
RUN uv sync --frozen --no-dev

# ---- runtime image: what `make run` and a plain `docker build .` produce -------------
# `docker build -t bondval . && docker run bondval` runs the solution. Tests: Dockerfile.test.
# No fixed USER: `make run` passes --user <your uid> so reports/ stays owned by you, and a plain
# `docker run -v $PWD/reports:/app/reports` still works without permission errors.
FROM base AS runtime
RUN mkdir -p /app/reports && chmod 777 /app/reports
ENTRYPOINT ["bondval"]
CMD ["run", "--data", "data/sample", "--out", "reports"]
