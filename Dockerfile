# ============================================================================
# Multi-stage Dockerfile for the PPML Serving API
# ============================================================================
# Stage 1 (builder): install Python deps into a prefix
# Stage 2 (runtime): copy only the installed deps + serving code + artifacts
# ============================================================================

# ---- Stage 1: Builder ----
FROM python:3.11-slim AS builder

WORKDIR /build

COPY requirements-serving.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-serving.txt

# ---- Stage 2: Runtime ----
FROM python:3.11-slim AS runtime

# Non-root user for security
RUN groupadd -r app && useradd -r -g app -d /app -s /sbin/nologin app

WORKDIR /app

# Copy installed Python packages
COPY --from=builder /install /usr/local

# Copy only the serving code (not the thesis training code)
COPY src/serving/ src/serving/
COPY src/__init__.py src/__init__.py
COPY scripts/serve.py scripts/serve.py

# Copy model artifacts (baked into image at build time)
COPY artifacts/ artifacts/

# Switch to non-root
USER app

EXPOSE 8000

ENV SERVING_HOST=0.0.0.0 \
    SERVING_PORT=8000 \
    SERVING_ARTIFACTS_DIR=artifacts \
    SERVING_LOG_LEVEL=INFO \
    SERVING_LOG_FORMAT=json \
    SERVING_ENVIRONMENT=production

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"

CMD ["python", "scripts/serve.py"]
