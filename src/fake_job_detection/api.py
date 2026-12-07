"""FastAPI inference service with Prometheus instrumentation and prediction logging."""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from fake_job_detection.evaluate import FakeJobPredictor

logger = logging.getLogger(__name__)

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.pt"))
PREPROCESSOR_PATH = Path(os.getenv("PREPROCESSOR_PATH", "models/preprocessor.joblib"))
PREDICTION_LOG_PATH = Path(os.getenv("PREDICTION_LOG_PATH", "monitoring/predictions.jsonl"))
STATIC_INDEX_PATH = Path(__file__).parent / "static" / "index.html"

REQUEST_COUNTER = Counter(
    "prediction_requests_total",
    "Total number of prediction requests received",
    ["endpoint", "status"],
)
PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Latency of prediction requests in seconds",
    ["endpoint"],
)
FRAUD_PREDICTION_COUNTER = Counter(
    "fraudulent_predictions_total",
    "Total number of job postings classified as fraudulent",
)
LAST_FRAUD_PROBABILITY = Gauge(
    "last_fraud_probability",
    "Most recent predicted fraud probability",
)


class JobPostingRequest(BaseModel):
    """Input schema matching Kaggle fake_job_postings fields."""

    title: str = Field(..., examples=["Senior Python Engineer"])
    location: str = Field(default="", examples=["TR, 34, Istanbul"])
    department: str = Field(default="", examples=["Engineering"])
    salary_range: str = Field(default="", examples=["70000-95000"])
    company_profile: str = Field(default="", examples=["Established SaaS company."])
    description: str = Field(..., examples=["Build scalable APIs and ML pipelines."])
    requirements: str = Field(default="", examples=["3+ years Python and SQL."])
    benefits: str = Field(default="", examples=["Health insurance and remote flexibility."])
    telecommuting: int = Field(default=0, ge=0, le=1)
    has_company_logo: int = Field(default=1, ge=0, le=1)
    has_questions: int = Field(default=0, ge=0, le=1)
    employment_type: str = Field(default="Full-time")
    required_experience: str = Field(default="Mid-Senior level")
    required_education: str = Field(default="Bachelor's Degree")
    industry: str = Field(default="Information Technology and Services")
    function: str = Field(default="Information Technology")


class PredictionResponse(BaseModel):
    """Prediction output schema."""

    fraud_probability: float
    is_fraudulent: bool
    label: str


class BatchPredictionRequest(BaseModel):
    """Batch prediction input schema."""

    postings: list[JobPostingRequest]


class BatchPredictionResponse(BaseModel):
    """Batch prediction output schema."""

    predictions: list[PredictionResponse]


predictor_state: dict[str, FakeJobPredictor | None] = {"predictor": None}


def _ensure_model_artifacts() -> None:
    """Train default model artifacts automatically if missing on a fresh clone."""
    if MODEL_PATH.exists() and PREPROCESSOR_PATH.exists():
        return
    logger.warning("Model artifacts missing; running quick bootstrap training so the API is ready.")
    from hydra import compose, initialize_config_dir

    from fake_job_detection.train import run_training

    config_dir = str((Path(__file__).resolve().parents[2] / "configs").resolve())
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name="config")
    run_training(cfg)


def get_predictor() -> FakeJobPredictor:
    """Lazily load predictor if not already initialized."""
    predictor = predictor_state.get("predictor")
    if predictor is None:
        _ensure_model_artifacts()
        if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model artifacts not found. Run training first (python -m fake_job_detection.train).",
            )
        predictor = FakeJobPredictor(MODEL_PATH, PREPROCESSOR_PATH)
        predictor_state["predictor"] = predictor
    return predictor


def _log_prediction(payload: dict, result: dict) -> None:
    """Append prediction input + output to JSONL log for Evidently drift analysis."""
    try:
        PREDICTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = {**payload, **result}
        with PREDICTION_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except Exception as exc:
        logger.warning("Failed to append prediction log: %s", exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Attempt to warm-load model artifacts on startup."""
    if MODEL_PATH.exists() and PREPROCESSOR_PATH.exists():
        predictor_state["predictor"] = FakeJobPredictor(MODEL_PATH, PREPROCESSOR_PATH)
        logger.info("Loaded model artifacts from %s", MODEL_PATH)
    yield
    predictor_state["predictor"] = None


app = FastAPI(
    title="Fake Job Posting Detection API",
    description="MLOps inference service for detecting fraudulent job advertisements.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def frontend() -> FileResponse:
    """Serve the interactive web frontend."""
    return FileResponse(STATIC_INDEX_PATH, headers={"Cache-Control": "no-store"})


@app.get("/health")
def health() -> dict[str, str | bool]:
    """Health check endpoint."""
    model_ready = predictor_state.get("predictor") is not None or (
        MODEL_PATH.exists() and PREPROCESSOR_PATH.exists()
    )
    return {"status": "ok", "model_ready": model_ready}


@app.post("/predict", response_model=PredictionResponse)
def predict(posting: JobPostingRequest) -> PredictionResponse:
    """Score a single job posting for fraud risk."""
    start = time.perf_counter()
    try:
        predictor = get_predictor()
        payload = posting.model_dump()
        result = predictor.predict([payload])[0]
        _log_prediction(payload, result)

        LAST_FRAUD_PROBABILITY.set(result["fraud_probability"])
        if result["is_fraudulent"]:
            FRAUD_PREDICTION_COUNTER.inc()
        REQUEST_COUNTER.labels(endpoint="/predict", status="200").inc()
        return PredictionResponse(**result)
    except HTTPException:
        REQUEST_COUNTER.labels(endpoint="/predict", status="503").inc()
        raise
    except Exception as exc:
        REQUEST_COUNTER.labels(endpoint="/predict", status="500").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        PREDICTION_LATENCY.labels(endpoint="/predict").observe(time.perf_counter() - start)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Score multiple job postings in a single batch."""
    start = time.perf_counter()
    try:
        predictor = get_predictor()
        payloads = [item.model_dump() for item in request.postings]
        results = predictor.predict(payloads)
        for payload, res in zip(payloads, results):
            _log_prediction(payload, res)
            if res["is_fraudulent"]:
                FRAUD_PREDICTION_COUNTER.inc()
        REQUEST_COUNTER.labels(endpoint="/predict/batch", status="200").inc()
        return BatchPredictionResponse(predictions=[PredictionResponse(**r) for r in results])
    except HTTPException:
        REQUEST_COUNTER.labels(endpoint="/predict/batch", status="503").inc()
        raise
    finally:
        PREDICTION_LATENCY.labels(endpoint="/predict/batch").observe(time.perf_counter() - start)


@app.get("/metrics")
def metrics() -> Response:
    """Expose Prometheus metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
