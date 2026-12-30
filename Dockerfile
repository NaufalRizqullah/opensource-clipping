# Standalone CPU editor. Keep the existing generation image as the default.
FROM python:3.11-slim-bookworm AS offline-base
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fontconfig \
    && rm -rf /var/lib/apt/lists/*
COPY requirements/editor.txt /tmp/editor.txt
RUN pip install --no-cache-dir -r /tmp/editor.txt

FROM offline-base AS offline
COPY clipping /app/clipping
COPY web/__init__.py /app/web/
COPY web/api /app/web/api
COPY scripts/studio_logging.py /app/scripts/
COPY web/fonts /opt/osc/assets/fonts
RUN groupadd -r appuser && useradd -r -g appuser -d /app appuser \
    && mkdir -p uploads outputs custom_fonts /var/lib/osc/editor \
    && chown -R appuser:appuser /app /var/lib/osc
USER appuser
ENV PYTHONUNBUFFERED=1 OSC_OFFLINE=1 OSC_WEB_EDITOR=1 OSC_ASSETS_DIR=/opt/osc/assets OSC_EDITOR_ROOT=/var/lib/osc/editor
EXPOSE 8000
CMD ["uvicorn", "web.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

# Optional web-only detector. The pinned wheel includes its local Haar cascade.
FROM offline-base AS vision-deps
RUN pip install --no-cache-dir --target /opt/detector numpy==1.26.4 opencv-python-headless==4.11.0.86 \
    && PYTHONPATH=/opt/detector python -c "import cv2; assert not cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml').empty()"

FROM offline AS offline-vision
COPY --from=vision-deps /opt/detector /opt/detector
ENV OSC_EDITOR_DETECTOR=opencv PYTHONPATH=/opt/detector

# Multi-stage build for smaller final image
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# ---- Final stage ----
FROM python:3.11-slim

WORKDIR /app

# Install FFmpeg, OpenCV dependencies, and Node.js (for yt-dlp JS challenges)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libgles2 \
    libegl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    nodejs \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual env from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

# Always upgrade yt-dlp to latest (YouTube bot-detection changes frequently)
RUN pip install --upgrade --no-cache-dir yt-dlp

# Copy application code
COPY . .

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser

# Create required directories
RUN mkdir -p /app/uploads /app/outputs /app/custom_fonts /tmp/Ultralytics /var/lib/osc/editor \
    && chown appuser:appuser /var/lib/osc/editor
RUN chown -R appuser:appuser /app /tmp/Ultralytics

# Switch to non-root user
USER appuser

# Expose FastAPI port
EXPOSE 8000

# Run FastAPI app
CMD ["uvicorn", "web.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
