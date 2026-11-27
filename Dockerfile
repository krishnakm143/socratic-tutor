FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SOCRATIC_DATA_DIR=/app/data \
    SOCRATIC_DB=/app/var/socratic.db \
    SOCRATIC_CHECKPOINT_DB=/app/var/checkpoints.db

WORKDIR /app
RUN useradd --create-home --uid 1000 tutor

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY data ./data
RUN pip install --no-cache-dir ".[persist]" && mkdir -p /app/var && chown -R tutor:tutor /app

USER tutor
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "socratic.api:app", "--host", "0.0.0.0", "--port", "8000"]
