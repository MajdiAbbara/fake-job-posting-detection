FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY data/ ./data/

RUN uv pip install --no-cache .

ENTRYPOINT ["python", "-m", "fake_job_detection.train"]
