"""PyTorch neural network architecture for fake job posting classification."""

from __future__ import annotations

import torch
from torch import nn


class FakeJobClassifier(nn.Module):
    """Multi-layer Perceptron classifier operating on TF-IDF + structured job posting features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (256, 128),
        dropout: float = 0.3,
        use_batch_norm: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.dropout = dropout
        self.use_batch_norm = use_batch_norm

        layers: list[nn.Module] = []
        in_features = input_dim
        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_features = hidden_dim

        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (batch_size,)."""
        return self.network(x).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return fraud probabilities in [0, 1]."""
        self.eval()
        logits = self.forward(x)
        return torch.sigmoid(logits)
