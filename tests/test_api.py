"""Functional tests for the FastAPI inference service."""

from __future__ import annotations

from pathlib import Path

import torch
from fastapi.testclient import TestClient

from fake_job_detection import api
from fake_job_detection.data import JobPostingPreprocessor, load_raw_dataset
from fake_job_detection.model import FakeJobClassifier


def _prepare_temp_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    df = load_raw_dataset(tmp_path / "sample.csv", sample_size_if_missing=80, seed=42)
    preprocessor = JobPostingPreprocessor(max_tfidf_features=100)
    X = preprocessor.fit_transform(df)

    model = FakeJobClassifier(input_dim=X.shape[1], hidden_dims=[32, 16], dropout=0.1)
    model_path = tmp_path / "model.pt"
    prep_path = tmp_path / "preprocessor.joblib"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": X.shape[1],
            "hidden_dims": [32, 16],
            "dropout": 0.1,
            "use_batch_norm": True,
        },
        model_path,
    )
    preprocessor.save(prep_path)
    return model_path, prep_path


def test_health_and_predict_endpoints(tmp_path: Path, monkeypatch) -> None:
    model_path, prep_path = _prepare_temp_artifacts(tmp_path)
    log_path = tmp_path / "predictions.jsonl"

    monkeypatch.setattr(api, "MODEL_PATH", model_path)
    monkeypatch.setattr(api, "PREPROCESSOR_PATH", prep_path)
    monkeypatch.setattr(api, "PREDICTION_LOG_PATH", log_path)
    api.predictor_state["predictor"] = None

    client = TestClient(api.app)
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "Fake Job Posting Detection System" in ui_resp.text

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"
    assert health_resp.json()["model_ready"] is True

    payload = {
        "title": "Work From Home Data Entry Clerk - Earn $500/Day",
        "description": "Immediate start! Send bank details to register.",
        "telecommuting": 1,
        "has_company_logo": 0,
    }
    pred_resp = client.post("/predict", json=payload)
    assert pred_resp.status_code == 200
    data = pred_resp.json()
    assert 0.0 <= data["fraud_probability"] <= 1.0
    assert data["label"] in ("FAKE", "REAL")
    assert log_path.exists()

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "prediction_requests_total" in metrics_resp.text
