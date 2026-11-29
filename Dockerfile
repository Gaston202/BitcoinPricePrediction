# Optional: the admin dashboard as a container, for hosts that run Docker. The recommended deployment is
# Render's native Python runtime (render.yaml, HOW_TO_RUN.md "Deploy (Render)"), which does not use this file.
# Replay mode: stored candles only, no API key, no background download.
#   make docker-build && make docker-run      -> http://127.0.0.1:7860

# ---- build stage (Python 3.12, as in .python-version: the pins in requirements.txt need it)
FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
COPY requirements.txt /tmp/
RUN /opt/venv/bin/pip install -r /tmp/requirements.txt

# ---- runtime stage
FROM python:3.12-slim
# libgomp1: the OpenMP runtime LightGBM loads
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# Hugging Face Spaces run the container as uid 1000; use the same id everywhere
RUN useradd --create-home --uid 1000 app
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    BTC_SYNC=0 \
    BTC_ALLOW_SYNC=0
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
RUN chown app:app /app
COPY --chown=app:app . .
USER app
# The frozen forward-test data -> data/live/, so Replay shows Oct-Nov 2026 without Binance, and the
# cleaned-candle cache is rebuilt. The quant model still trains on first use into models/.
RUN python scripts/run_forward_test.py seed-live && mkdir -p models

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/data/status', timeout=4)"
CMD ["sh", "-c", "exec uvicorn dashboard.app:app --host 0.0.0.0 --port ${PORT}"]
