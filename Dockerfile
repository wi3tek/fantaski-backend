# syntax=docker/dockerfile:1.7
# Multi-stage, multi-arch (linux/amd64 for Render, linux/arm64 for Oracle Cloud Ampere A1)
# Lightweight production Dockerfile — NumPy inference only (no PyTorch / scikit-learn / pandas)

# ---------- Stage 1: Builder ----------
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# Build tools stay strictly inside the builder stage (never shipped to runtime)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create isolated virtual environment for clean copy to runtime stage
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# ---------- Stage 2: Runtime ----------
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="FantaSKI Backend API" \
      org.opencontainers.image.description="Lightweight multi-arch FastAPI backend (amd64/arm64, NumPy inference)"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=8000 \
    UVICORN_WORKERS=1

# Copy prebuilt virtualenv from builder (no compilers in final image)
COPY --from=builder /opt/venv /opt/venv

# Run as non-root user for production hardening
RUN groupadd --system --gid 1000 appuser \
    && useradd --system --uid 1000 --gid appuser --home-dir /app --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY --chown=appuser:appuser . .

USER appuser

EXPOSE 8000

# Dependency-free healthcheck (no curl needed in runtime image)
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.getenv('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)" || exit 1

# Render Free: UVICORN_WORKERS=1 (512 MB RAM)
# Oracle Cloud Always Free (Ampere A1): override UVICORN_WORKERS=2 via env / docker-compose
# Note: with UVICORN_WORKERS > 1 keep ENABLE_IN_PROCESS_SCHEDULER=false to avoid duplicate scheduler loops.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${UVICORN_WORKERS:-1} --proxy-headers --forwarded-allow-ips='*'"]
