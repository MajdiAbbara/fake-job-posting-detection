# Fake Job Posting Detection System

End-to-end MLOps system for detecting fraudulent job postings using **PyTorch**, **Hydra**, **FastAPI**, **Docker**, **Prometheus**, **Evidently**, and **GitHub Actions**.

## Team

- **Mecdi Abbara** (`230504544`) — [`MajdiAbbara`](https://github.com/MajdiAbbara)
- **Eye Khatabi** (`240504556`)

## Project Overview

Online recruitment platforms frequently receive deceptive job listings designed to harvest personal data or collect upfront fees. This project builds an automated binary classifier combining TF-IDF n-gram text representations (`title`, `company_profile`, `description`, `requirements`, `benefits`) with structured metadata (`telecommuting`, `has_company_logo`, `has_questions`, `employment_type`, `required_experience`, `required_education`, `industry`) in a PyTorch Multi-Layer Perceptron (`FakeJobClassifier`).

### Dataset

Designed for the Kaggle **Real / Fake Job Posting Prediction** dataset (`data/raw/fake_job_postings.csv`). If the Kaggle CSV is not present locally, `load_raw_dataset()` automatically generates a deterministic schema-compatible sample dataset so training, testing, and API serving work out of the box.

## Repository Structure

```text
fake-job-posting-detection/
├── .github/workflows/ci.yml      # GitHub Actions CI (ruff + pytest)
├── .pre-commit-config.yaml       # Pre-commit hooks (ruff, yaml, whitespace)
├── configs/                      # Hydra configuration files
├── data/                         # Raw & processed datasets
├── dockerfiles/                  # Training & API Dockerfiles
├── models/                       # Saved PyTorch checkpoints & preprocessor
├── monitoring/                   # Prometheus config, alert rules, drift reports
├── reports/                      # Course project report & figures
├── src/fake_job_detection/       # Application source code
└── tests/                        # Unit and API functional tests
```

## Quickstart

### 1. Install Dependencies (`uv`)

```bash
uv sync --python 3.11
```

### 2. Train the Model

```bash
uv run python -m fake_job_detection.train
```

Override hyperparameters via Hydra:

```bash
uv run python -m fake_job_detection.train training.epochs=15 training.learning_rate=0.0005
```

Enable `cProfile` bottleneck profiling:

```bash
uv run python -m fake_job_detection.train training.profile=true
```

### 3. Run the FastAPI Service

```bash
uv run uvicorn fake_job_detection.api:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

### 4. Run Tests & Linting

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest
```

### 5. Docker & Monitoring

```bash
docker compose up --build
```

- FastAPI service: `http://localhost:8000/docs`
- Prometheus metrics & alerts: `http://localhost:9090`
- Evidently drift report:

```bash
uv run python -m fake_job_detection.monitoring
```
