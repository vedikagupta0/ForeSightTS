# Hugging Face Space (SDK: Docker). One container: nginx + Streamlit + FastAPI.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends nginx libgomp1 \
    && rm -rf /var/lib/apt/lists/*          # libgomp1: OpenMP, needed by LightGBM / XGBoost

RUN useradd -m -u 1000 app
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app:app . .
RUN mkdir -p /tmp/fsts_cache && chown -R app:app /tmp/fsts_cache
USER app

ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["sh", "deploy/start.sh"]
