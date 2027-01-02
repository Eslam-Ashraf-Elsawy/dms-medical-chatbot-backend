# =============================================================================
# Stage 1: Builder (compile wheels into isolated virtualenv)
# =============================================================================
FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir -U pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# =============================================================================
# Stage 2: Runtime (slim, non-root, CPU-ready with optional GPU compatibility)
# =============================================================================
FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="/app/src" \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Runtime libs (ffmpeg/libsndfile for audio decoding + curl for container healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -m -s /bin/false appuser

# Copy application code, seed directory JSON, and bilingual medical KB markdown files
COPY --chown=appuser:appgroup src/ /app/src/
COPY --chown=appuser:appgroup data/hospital_seed.json /app/data/hospital_seed.json
COPY --chown=appuser:appgroup data/medical_kb/ /app/data/medical_kb/
COPY --chown=appuser:appgroup docker/entrypoint.sh /app/entrypoint.sh

# Normalize CRLF -> LF on entrypoint for Windows-built images and prepare writable storage/cache dirs
RUN sed -i 's/\r$//' /app/entrypoint.sh && \
    chmod +x /app/entrypoint.sh && \
    mkdir -p /app/storage /app/cache && \
    chown -R appuser:appgroup /app

WORKDIR /app/src
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/v1/health || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
