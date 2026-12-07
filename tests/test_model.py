"""Unit tests for the PyTorch FakeJobClassifier model."""

from __future__ import annotations

import torch

from fake_job_detection.model import FakeJobClassifier


def test_model_forward_shape_and_probabilities() -> None:
    model = FakeJobClassifier(input_dim=64, hidden_dims=[32, 16], dropout=0.1, use_batch_norm=True)
    x = torch.randn(8, 64)

    logits = model(x)
    assert logits.shape == (8,)

    probs = model.predict_proba(x)
    assert probs.shape == (8,)
    assert torch.all(probs >= 0.0) and torch.all(probs <= 1.0)
