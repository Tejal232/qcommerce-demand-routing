# Two-stage build. The default target is the API/batch image on CPU wheels.
# Build args keep torch and the geo stack out of the Lambda artifact.
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

# ortools and lightgbm need libgomp; curl is for the healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts

ARG INSTALL_DEEP=0
ARG INSTALL_GEO=0
RUN pip install --upgrade pip && pip install . \
    && if [ "$INSTALL_DEEP" = "1" ]; then pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch>=2.2"; fi \
    && if [ "$INSTALL_GEO" = "1" ]; then pip install "osmnx>=1.9" "shapely>=2.0"; fi

# Non-root runtime user; /out and /data are the only writable paths.
RUN useradd -m -u 10001 appuser && mkdir -p /out /data && chown -R appuser /app /out /data
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:8000/v1/health || exit 1

CMD ["uvicorn", "qcommerce.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

# ---- batch target: nightly forecast + solve + simulate, no HTTP server -------
FROM base AS batch
ENTRYPOINT ["python", "-m", "qcommerce.cli"]
CMD ["run-all"]

# ---- lambda target: zip the API layer only, no torch, no osmnx ---------------
FROM base AS lambda
RUN pip install --no-cache-dir "mangum>=0.17" && pip uninstall -y uvicorn || true
CMD ["python", "-c", "import qcommerce.api.handlers as h; print(h.handler)"]
