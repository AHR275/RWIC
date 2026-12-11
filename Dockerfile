FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system rwic \
    && useradd --system --gid rwic --create-home rwic \
    && mkdir -p /app/models \
    && chown rwic:rwic /app/models

COPY pyproject.toml README.md ./
COPY app ./app
COPY --chown=rwic:rwic models/best_model.pt ./models/best_model.pt

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir ".[inference]"

USER rwic

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD ["python", "-c", "import json, os, urllib.request; port=os.getenv('PORT', '8000'); assert json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3))['model_loaded']"]

CMD ["sh", "-c", "exec python -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
