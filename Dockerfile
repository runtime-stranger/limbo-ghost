FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LIMBO_HOST=0.0.0.0 \
    LIMBO_PORT=8000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY artifacts/ ./artifacts/ 2>/dev/null || true
COPY frontend/ ./frontend/

ENV PYTHONPATH=/app/src
EXPOSE 8000

CMD ["uvicorn", "limbo_ghost.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
