# Stylesheet and the browser pose library
FROM node:22-slim AS web
WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci
COPY static ./static
RUN npm run css

FROM python:3.15-slim
# Safe defaults for a public server: no YouTube downloads, and visitors cannot retrain the model.
ENV PERFECT_SHOT_YOUTUBE=0 \
    PERFECT_SHOT_TRAINING=0 \
    PERFECT_SHOT_WORKERS=2 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgl1 libglib2.0-0 libegl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# The CPU build of PyTorch: the default Linux one drags in gigabytes of GPU libraries.
RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt
RUN mkdir models data \
    && curl -fsSL --retry 3 -o models/pose_landmarker_full.task \
       https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task \
    && curl -fsSL --retry 3 -o models/efficientdet_lite0.tflite \
       https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/latest/efficientdet_lite0.tflite
COPY app ./app
COPY config ./config
COPY scripts ./scripts
COPY --from=web /web/static ./static
COPY --from=web /web/node_modules/@mediapipe/tasks-vision ./node_modules/@mediapipe/tasks-vision
# Train now, so the first visitor does not wait for it
RUN python scripts/train.py > /dev/null && rm -f data/synthetic_*.npz
RUN useradd --create-home runner
USER runner
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=40s CMD curl -fs "http://localhost:${PORT:-8000}/api/config" || exit 1
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
