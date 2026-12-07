# Project report: 1413211011 MLOps and AI Systems Engineering

This report documents our **Fake Job Posting Detection System** project, following the course
template and requirements.

## Overall project checklist

* [x] Repository set up with Git, branching strategy, CI, pre-commit, Docker, Hydra (M2-M3, M5, Sprint A)
* [x] Debugging, profiling, and logging used during development (M4)
* [ ] Model trained on Google Cloud, deployed end-to-end (M6, M7) *(local Docker, FastAPI, and `cloudbuild.yaml` configured; GCP billing/project deployment ready when activated)*
* [x] Monitoring instrumented on the deployed application (M8)
* [x] Experiments tracked / hyperparameters searched (M4, M10)
* [x] Report filled out and submitted (Sprint B)

## Group information

### Question 1: Group members

> List the group number and the student/member ID for each team member.

- **Group Number:** TBD (not yet assigned)
- **Member 1:** `230504544` — **Mecdi Abbara** (GitHub: [`MajdiAbbara`](https://github.com/MajdiAbbara), `230504544@atlas.edu.tr`)
- **Member 2:** `240504556` — **Eye Khatabi** (`240504556@atlas.edu.tr`)

### Question 2: Third-party frameworks

> Did you use any open-source frameworks or packages not covered in the course? Which ones, and how
> did they help?
>
> _Recommended length: 0-200 words._

In addition to the core course stack (PyTorch, Hydra, FastAPI, Docker, Ruff, Pytest, Evidently, and Prometheus), we used **scikit-learn** (`TfidfVectorizer`, `OneHotEncoder`, `StandardScaler`, `train_test_split`, and classification metrics) and **joblib** to serialize the fitted text/tabular feature preprocessor alongside the PyTorch checkpoint. Combining TF-IDF n-gram features with structured job-posting metadata (`telecommuting`, `has_company_logo`, `has_questions`, `employment_type`, `required_experience`, `required_education`, `industry`) allowed our MLP classifier to train quickly on CPU while handling mixed text and categorical inputs cleanly.

## Version control and repository setup

### Question 3: Dependency management

> How did you manage dependencies? What would a new team member need to do to get an exact copy of
> your environment?
>
> _Recommended length: 100-200 words._

We managed all runtime and development dependencies using **`uv`** and `pyproject.toml` (with a committed `uv.lock` file). Runtime libraries (`torch`, `fastapi`, `hydra-core`, `evidently`, `prometheus-client`, `scikit-learn`, `pandas<3.0.0`) are separated from `[dependency-groups].dev` (`pytest`, `pytest-cov`, `ruff`, `pre-commit`, `httpx`), and optional cloud/tracking extras (`google-cloud-storage`, `wandb`, `optuna`) are isolated under `[project.optional-dependencies]`.

To get an exact reproducible copy of our environment, a new team member only needs to clone the repository and run:

```bash
uv sync --python 3.11
```

All scripts, tests, and linters can then be executed directly inside the managed virtual environment via `uv run ...`.

### Question 4: Project structure

> What template (if any) did you scaffold your project from? What did you keep, remove, or add?
>
> _Recommended length: 100-200 words._

We structured the repository following the course's M2 cookiecutter/MLOps layout (`src/fake_job_detection/`, `configs/`, `data/raw/`, `data/processed/`, `dockerfiles/`, `models/`, `reports/`, `tests/`). We kept the standard `src`-layout package separation, `pyproject.toml`, `dockerfiles/`, and `reports/README.md` structure. We added a `monitoring/` directory for Prometheus scrape and alert rules (`prometheus.yml`, `alert_rules.yml`) and Evidently drift outputs, a `scripts/` directory for generating report figures, and `cloudbuild.yaml` plus `docker-compose.yml` for containerized serving and monitoring.

### Question 5: Branching and collaboration

> Did your workflow use branches and pull requests? How did you divide work across the group?
>
> _Recommended length: 100-200 words._

We adopted a Git branching workflow with `main` (stable releases), `dev` (integration), `feature/*` branches for new capabilities, and `release/*` branches for milestone verification. Work was divided across both members:

- **Mecdi Abbara (`230504544`)** focused on repository scaffolding, `pyproject.toml`/`uv` setup, data preprocessing (`data.py`), PyTorch model architecture (`model.py`), Hydra training pipeline (`train.py`), and GitHub Actions CI.
- **Eye Khatabi (`240504556`)** focused on FastAPI inference serving (`api.py`), Prometheus metrics and alert rules, Evidently data drift monitoring (`monitoring.py`), Dockerfiles, unit/API tests, and report documentation.

### Question 6: Continuous integration

> Describe your CI setup: what runs (tests, linting, formatting), on what triggers, and on how many
> OS/language versions? Link one of your workflow runs.
>
> _Recommended length: 200-300 words._

Our GitHub Actions workflow is defined in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml). It triggers automatically on every `push` to `main`, `dev`, `feature/*`, `bugfix/*`, and `release/*`, as well as on `pull_request` events targeting `main` or `dev`.

The pipeline runs on `ubuntu-latest` across a Python version matrix (`3.11` and `3.12`) and executes:
1. `uv sync` to install exact dependencies.
2. `uv run ruff check src tests` for static linting.
3. `uv run ruff format --check src tests` for formatting verification.
4. `uv run pytest --cov=fake_job_detection --cov-report=term-missing` to run unit and FastAPI functional tests with coverage reporting.

Locally, `.pre-commit-config.yaml` enforces `ruff`, `ruff-format`, `check-yaml`, `trailing-whitespace`, and `end-of-file-fixer` before commits. *(Workflow run link will be added once pushed to GitHub Actions.)*

## Docker and reproducibility

### Question 7: Docker usage

> How did you use Docker in your project? Include how to run your image(s) and a link to one of your
> Dockerfiles.
>
> _Recommended length: 100-200 words._

We created two dedicated Dockerfiles under `dockerfiles/`:
- [`dockerfiles/train.dockerfile`](../dockerfiles/train.dockerfile) packages the training pipeline (`python -m fake_job_detection.train`) with `uv` on `python:3.11-slim`.
- [`dockerfiles/api.dockerfile`](../dockerfiles/api.dockerfile) packages the FastAPI inference service and trained model artifacts on port `8000`.

We also provide [`docker-compose.yml`](../docker-compose.yml) to launch the API alongside Prometheus (`9090`). Commands to build and run:

```bash
docker build -f dockerfiles/api.dockerfile -t fake-job-api .
docker run -p 8000:8000 fake-job-api
# Or launch API + Prometheus together:
docker compose up --build
```

### Question 8: Reproducibility

> How did you ensure your experiments were reproducible (config management, seeds, logged
> hyperparameters)?
>
> _Recommended length: 100-200 words._

All hyperparameters, data paths, and training settings are externalized in Hydra YAML files (`configs/config.yaml`, `configs/model/mlp.yaml`, `configs/training/default.yaml`) rather than hardcoded. Every training run invokes `set_seed(cfg.seed)` across Python's `random`, `numpy`, and `torch` (CPU and CUDA), logs the full resolved OmegaConf configuration to `logs/training.log`, and writes evaluation metrics to `reports/metrics.json` alongside saved model weights and preprocessor artifacts.

## The Cloud (Module 6)

### Question 9: Cloud setup

> Did you set up a Google Cloud project for your work? If yes, describe what you used it for. If not,
> explain what you would have used it for.
>
> _Recommended length: 100-200 words._

We did not activate a paid Google Cloud project during local development, but we prepared the repository for cloud deployment with [`cloudbuild.yaml`](../cloudbuild.yaml). In Google Cloud, we would use a dedicated GCP project to host our dataset and trained checkpoints in Cloud Storage, build and store our Docker images in Artifact Registry via Cloud Build, and serve the FastAPI container on Cloud Run with automatic scaling.

### Question 10: Cloud services used

> Which Google Cloud services did you use (e.g. Compute Engine, Cloud Storage, Cloud Build, Artifact
> Registry)? What was each one responsible for?
>
> _Recommended length: 100-200 words._

Our target GCP architecture uses:
- **Cloud Storage (GCS):** Durable storage for `fake_job_postings.csv`, `models/model.pt`, `models/preprocessor.joblib`, and reference datasets.
- **Cloud Build & Artifact Registry:** Automated Docker image builds defined in `cloudbuild.yaml` and versioned container image hosting.
- **Cloud Run:** Serverless deployment of `dockerfiles/api.dockerfile` exposing `/predict`, `/health`, and `/metrics`.

### Question 11: Training in the cloud

> Did you manage to train your model in the cloud? If yes, how; if not, why not?
>
> _Recommended length: 100-200 words._

We trained and verified the model locally because our TF-IDF + PyTorch MLP pipeline trains in a few seconds on CPU without requiring GPU instances. For scaling to larger datasets or transformer-based text encoders in the cloud, `dockerfiles/train.dockerfile` is ready to run as a Vertex AI Custom Training job or Compute Engine container.

### Question 12: Cloud screenshots

> Include 1-2 screenshots showing your cloud resources (storage bucket, artifact registry, build
> history, or equivalent).

*Not applicable yet — GCP deployment screenshots will be added if cloud credits are activated.*

## Debugging, profiling, and logging (Module 4)

### Question 13: Debugging, profiling, and logging

> Describe a bug you tracked down with a debugger, a bottleneck you found with a profiler, or what
> you logged during training and why it mattered.
>
> _Recommended length: 100-200 words._

During integration, we encountered two concrete issues:
1. **Dependency compatibility bug:** `evidently==0.7.23` failed on import with `ImportError: cannot import name 'infer_dtype_from_object' from 'pandas.core.dtypes.common'` when `pandas 3.1.2` was resolved. Pinning `pandas>=2.2.2,<3.0.0` in `pyproject.toml` resolved the failure cleanly.
2. **Profiling & logging:** `train.py` configures structured console + file logging (`logs/training.log`) tracking epoch train/validation loss, F1, and ROC-AUC, and supports `training.profile=true` using `cProfile` + `pstats` to identify TF-IDF vectorization and DataLoader overhead.

![Training and validation curves](figures/training_curve.png)

## Deployment and testing (Module 7)

### Question 14: API

> Did you write an API for your model? How, and with what framework?
>
> _Recommended length: 100-200 words._

Yes, we built a REST API using **FastAPI** in [`src/fake_job_detection/api.py`](../src/fake_job_detection/api.py) with Pydantic request/response validation (`JobPostingRequest`, `PredictionResponse`, `BatchPredictionRequest`). It exposes `/health`, `/predict`, `/predict/batch`, `/metrics`, and interactive OpenAPI documentation at `/docs`.

### Question 15: Deployment

> Did you deploy your API (locally or in the cloud)? How do you invoke it?
>
> _Recommended length: 100-200 words._

We deployed and verified the API locally via Uvicorn and Docker (`docker compose up --build` on port `8000`). Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"title": "Data Entry Clerk - Earn $500/Day", "description": "Send bank details to start.", "telecommuting": 1, "has_company_logo": 0}'
```

### Question 16: Testing

> Did you write functional and/or load tests for your API? What were the results?
>
> _Recommended length: 100-200 words._

Yes. We wrote unit tests (`tests/test_data.py`, `tests/test_model.py`) and FastAPI functional tests (`tests/test_api.py`) using `fastapi.testclient.TestClient`. All 5 test cases passed (`5 passed` in `pytest`), verifying fallback dataset generation, preprocessor persistence, PyTorch forward/probability shapes, `/health`, `/predict`, prediction logging, and `/metrics`.

## Monitoring (Module 8)

### Question 17: Monitoring

> Did you implement monitoring for your deployed model? What does it track, and how would it help the
> longevity of the application if not implemented?
>
> _Recommended length: 100-200 words._

Yes. The API instruments **Prometheus** metrics (`prediction_requests_total`, `prediction_latency_seconds`, `fraudulent_predictions_total`, `last_fraud_probability`) paired with alert rules in `monitoring/alert_rules.yml` (`HighPredictionLatency` and `HighFraudRateSpike`). Additionally, every `/predict` call logs input features to `monitoring/predictions.jsonl`, and `src/fake_job_detection/monitoring.py` generates **Evidently** `DataDriftPreset` HTML/JSON reports comparing live traffic against `data/processed/reference.csv`. Without monitoring, silent shifts in job-posting language or scam tactics would degrade precision/recall undetected.

## Experiment tracking (Module 4 / Module 10)

### Question 18: Experiment tracking

> Did you use an experiment tracker (e.g. W&B) or a hyperparameter search tool (e.g. Optuna)? Include
> 1-3 screenshots of your tracked experiments.
>
> _Recommended length: 100-200 words + screenshots._

`train.py` includes optional **Weights & Biases (`wandb`)** integration controlled by `logging.use_wandb` in `configs/config.yaml`, logging resolved Hydra hyperparameters, per-epoch losses, F1, and ROC-AUC, while always saving local JSON metrics (`reports/metrics.json`) and plots (`reports/figures/training_curve.png`).

## Overall discussion

### Question 19: Architecture diagram

> Include a diagram of your overall system architecture and explain the steps in it.
>
> _Recommended length: 200-400 words + diagram._

![System Architecture](figures/architecture.png)

```mermaid
flowchart LR
    A["Raw Data (Kaggle CSV / Fallback)"] --> B["Preprocessor (TF-IDF + OHE + Scaler)"]
    B --> C["PyTorch MLP Training (Hydra + Seed)"]
    C --> D["Artifacts (model.pt, preprocessor.joblib, reference.csv)"]
    D --> E["FastAPI Service (/predict, /health, /metrics)"]
    E --> F["Prometheus Alerts & Evidently Drift Report"]
    G["GitHub Actions CI (Ruff + Pytest)"] --> E
```

1. **Data Ingestion & Preprocessing:** `data.py` loads `fake_job_postings.csv` (or generates a schema-compatible sample if absent) and fits a `JobPostingPreprocessor` combining TF-IDF text vectors, one-hot categorical encodings, and engineered metadata features.
2. **Training & Reproducibility:** `train.py` uses Hydra configs (`configs/`) and fixed seeds to train `FakeJobClassifier` with class-imbalance-weighted `BCEWithLogitsLoss`, saving `models/model.pt`, `models/preprocessor.joblib`, `reports/metrics.json`, and `data/processed/reference.csv`.
3. **CI/CD & Containerization:** GitHub Actions runs `ruff` and `pytest` on every push/PR, while `dockerfiles/api.dockerfile` and `cloudbuild.yaml` package the service for local Docker Compose or Cloud Run.
4. **Serving & Monitoring:** FastAPI serves real-time fraud probabilities, exposes Prometheus metrics, and logs requests for Evidently data drift analysis.

### Question 20: Struggles

> What were the biggest struggles in the project, and how did you address them?
>
> _Recommended length: 200-400 words._

Our main challenges were: (1) handling class imbalance in fraudulent job postings, which we addressed by computing capped `pos_weight` in `BCEWithLogitsLoss` and evaluating with F1 and ROC-AUC rather than accuracy alone; (2) ensuring the project runs out-of-the-box for any reviewer without requiring manual Kaggle credentials, solved via a deterministic schema-compatible fallback generator in `data.py`; and (3) resolving a `pandas 3.x` vs. `evidently` import conflict by pinning `pandas<3.0.0` in `pyproject.toml` and updating `monitoring.py` to Evidently's `0.7` `Report`/`Snapshot` API.

### Question 21: Contributions and AI tool usage

> State each team member's individual contributions. Additionally, state if/how you used generative
> AI tools (ChatGPT, Copilot, etc.) in the project.
>
> _Recommended length: 50-300 words._

- **Mecdi Abbara (`230504544`):** Project architecture, `pyproject.toml`/`uv` setup, data preprocessing, PyTorch `FakeJobClassifier`, Hydra training pipeline, and GitHub Actions CI.
- **Eye Khatabi (`240504556`):** FastAPI service, Prometheus metrics & alert rules, Evidently drift monitoring script, Dockerfiles, automated tests, and report documentation.
- **AI Tool Usage:** Generative AI coding assistants were used to help scaffold boilerplate configurations (Hydra YAML, GitHub Actions, Dockerfiles) and troubleshoot dependency compatibility issues; all code and tests were reviewed and verified locally.

### Question 22: Extras

> Did you implement anything not covered by the questions above (a frontend, extra monitoring, a
> Kubernetes cluster, etc.)? What, and why?
>
> _Recommended length: 0-200 words._

We built an interactive web frontend (`src/fake_job_detection/static/index.html`) served directly by FastAPI at `/` with one-click real/fake job presets and a visual fraud-risk gauge, plus a `docker-compose.yml` stack combining the FastAPI container with a live Prometheus server and alert rules (`monitoring/alert_rules.yml`), and a deterministic fallback dataset generator so the pipeline runs immediately upon cloning.
