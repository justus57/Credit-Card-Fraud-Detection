FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY fraud ./fraud
COPY app.py fraud_detection.py pyproject.toml ./

# Run as an unprivileged user
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/artifacts /app/data \
    && chown -R app /app
USER app

ENV FRAUD_MODEL_DIR=/app/artifacts \
    FRAUD_DATA_PATH=/app/data/creditcard.csv \
    FRAUD_LOG_JSON=true

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Default: the scoring API. docker-compose.yml also runs training and the dashboard from this image.
CMD ["uvicorn", "fraud.api:app", "--host", "0.0.0.0", "--port", "8000"]
