# Standalone CPU editor. Keep the existing generation image as the default.
FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254 AS offline-base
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
RUN cd /opt/osc/assets/fonts && sha256sum *.ttf > ../fonts.sha256 && fc-cache -f
RUN groupadd -r appuser && useradd -r -g appuser -d /app appuser \
    && mkdir -p uploads outputs custom_fonts /var/lib/osc/editor \
    && chown -R appuser:appuser /app /var/lib/osc
USER appuser
ENV PYTHONUNBUFFERED=1 OSC_OFFLINE=1 OSC_WEB_EDITOR=1 OSC_ASSETS_DIR=/opt/osc/assets OSC_EDITOR_ROOT=/var/lib/osc/editor OSC_EDITOR_RELEASE=editor-v5
EXPOSE 8000
CMD ["uvicorn", "web.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

# Optional web-only detector. The pinned wheel includes its local Haar cascade.
FROM offline-base AS vision-deps
RUN pip install --no-cache-dir --target /opt/detector numpy==1.26.4 opencv-python-headless==4.11.0.86 \
    && PYTHONPATH=/opt/detector python -c "import cv2; assert not cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml').empty()"

FROM offline AS offline-vision
COPY --from=vision-deps /opt/detector /opt/detector
ENV OSC_EDITOR_DETECTOR=opencv PYTHONPATH=/opt/detector

FROM offline-base AS auto-deps
COPY requirements/editor-auto.txt /tmp/auto.txt
RUN pip install --no-cache-dir --target /opt/auto -r /tmp/auto.txt

FROM offline-base AS auto-model
COPY scripts/editor-model.py /tmp/editor-model.py
RUN python /tmp/editor-model.py

FROM offline-base AS auto-ranker
COPY scripts/editor-ranker.py /tmp/editor-ranker.py
RUN python /tmp/editor-ranker.py

FROM offline-vision AS offline-auto
COPY --from=auto-deps /opt/auto /opt/auto
COPY --from=auto-model /opt/whisper /opt/whisper
COPY --from=auto-ranker /opt/ranker /opt/ranker
ENV PYTHONPATH=/opt/detector:/opt/auto OSC_WHISPER_DIR=/opt/whisper OSC_RANKER_DIR=/opt/ranker HF_HUB_OFFLINE=1
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('/opt/whisper', device='cpu', compute_type='int8', local_files_only=True)"

FROM node:24-bookworm-slim AS link-js
FROM offline-base AS offline-links
COPY --from=link-js /usr/local/bin/node /usr/local/bin/node
RUN pip install --no-cache-dir 'yt-dlp[default]==2026.12.12'
COPY web/links /app/links
USER nobody
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
CMD ["uvicorn", "links.server:app", "--host", "0.0.0.0", "--port", "8090", "--no-access-log"]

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
