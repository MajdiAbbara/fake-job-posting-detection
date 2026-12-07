FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY models/ ./models/

RUN uv pip install --no-cache .

EXPOSE 8000

CMD ["uvicorn", "fake_job_detection.api:app", "--host", "0.0.0.0", "--port", "8000"]
