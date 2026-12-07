# syntax=docker/dockerfile:1

# 1. Build the web app.
FROM node:22-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# 2. Install the Python package and produce the model artefacts.
FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install ".[pipeline]"
COPY configs/ configs/
# Simulation and training are deterministic (fixed seeds), so the image always contains the same model.
RUN interdict simulate --out data/sim && interdict features --data data/sim && interdict train --data data/sim --out artefacts

# 3. Runtime image.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    INTERDICT_ARTEFACT_DIR=/app/artefacts INTERDICT_DATA_DIR=/app/data/sim INTERDICT_WEB_DIR=/app/web/dist
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 interdict
WORKDIR /app
COPY --from=build /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=build /usr/local/bin/interdict /usr/local/bin/uvicorn /usr/local/bin/
COPY --from=build /app/configs configs
COPY --from=build /app/data data
COPY --from=build /app/artefacts artefacts
COPY --from=web /web/dist web/dist
USER interdict
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["interdict", "serve", "--host", "0.0.0.0", "--port", "8000"]
