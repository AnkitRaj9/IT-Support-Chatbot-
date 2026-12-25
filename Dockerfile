FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# install dependencies first, so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy only what the app needs
COPY src/ src/
COPY guardrails/ guardrails/
COPY static/ static/
COPY data/ data/

# run as a non-root user
RUN useradd -m appuser && chown -R appuser /app
USER appuser

# Render sets PORT. The default 8000 is for running it locally.
CMD ["sh", "-c", "uvicorn src.rag_project.api_endpoints:app --host 0.0.0.0 --port ${PORT:-8000}"]
