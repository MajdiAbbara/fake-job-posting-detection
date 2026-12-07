"""Model evaluation and single-record inference helper."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from fake_job_detection.data import JobPostingPreprocessor
from fake_job_detection.model import FakeJobClassifier

logger = logging.getLogger(__name__)


class FakeJobPredictor:
    """Loads trained PyTorch checkpoint and preprocessor for inference."""

    def __init__(
        self, model_path: str | Path, preprocessor_path: str | Path, device: str = "cpu"
    ) -> None:
        self.device = torch.device(device)
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model = FakeJobClassifier(
            input_dim=checkpoint["input_dim"],
            hidden_dims=checkpoint["hidden_dims"],
            dropout=checkpoint["dropout"],
            use_batch_norm=checkpoint["use_batch_norm"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.preprocessor = JobPostingPreprocessor.load(preprocessor_path)

    def predict(
        self, records: list[dict[str, Any]], threshold: float = 0.5
    ) -> list[dict[str, Any]]:
        """Predict fraud probability and label for a batch of job posting dictionaries."""
        df = pd.DataFrame(records)
        features = self.preprocessor.transform(df)
        tensor = torch.tensor(features, dtype=torch.float32, device=self.device)
        probs = self.model.predict_proba(tensor).cpu().numpy()

        outputs: list[dict[str, Any]] = []
        for prob in probs:
            prob_float = float(prob)
            outputs.append(
                {
                    "fraud_probability": round(prob_float, 4),
                    "is_fraudulent": bool(prob_float >= threshold),
                    "label": "FAKE" if prob_float >= threshold else "REAL",
                }
            )
        return outputs
