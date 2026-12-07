"""Hydra-configured training script for Fake Job Posting Detection."""

from __future__ import annotations

import cProfile
import json
import logging
import pstats
from pathlib import Path
from typing import Any

import hydra
import matplotlib
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from fake_job_detection.data import (
    TARGET_COLUMN,
    JobPostingDataset,
    JobPostingPreprocessor,
    load_raw_dataset,
    prepare_splits,
)
from fake_job_detection.model import FakeJobClassifier
from fake_job_detection.utils import resolve_device, set_seed, setup_logging

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)


def _to_abs(path_str: str) -> Path:
    """Resolve relative paths against the original working directory under Hydra."""
    try:
        return Path(hydra.utils.to_absolute_path(path_str))
    except ValueError:
        return Path(path_str).resolve()


def compute_binary_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Compute F1, precision, recall, and ROC-AUC safely."""
    y_pred = (y_prob >= threshold).astype(int)
    metrics: dict[str, float] = {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = 0.0
    return metrics


def evaluate_loader(
    model: FakeJobClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    """Run evaluation over a DataLoader and return mean loss and classification metrics."""
    model.eval()
    total_loss = 0.0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device)
            targets = targets.to(device)
            logits = model(features)
            loss = criterion(logits, targets)
            total_loss += float(loss.item()) * len(targets)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(targets.cpu().numpy())

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_targets)
    avg_loss = total_loss / max(len(y_true), 1)
    return avg_loss, compute_binary_metrics(y_true, y_prob)


def _save_training_curve(history: list[dict[str, float]], out_path: Path) -> None:
    """Save loss and validation F1 plot for reporting."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]
    val_f1s = [row["val_f1"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_losses, label="Train Loss", marker="o")
    axes[0].plot(epochs, val_losses, label="Val Loss", marker="s")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, val_f1s, label="Val F1", color="green", marker="o")
    axes[1].set_title("Validation F1 Score")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_training(cfg: DictConfig) -> dict[str, Any]:
    """Execute the full training, validation, test evaluation, and artifact saving pipeline."""
    setup_logging(cfg.logging.level, _to_abs(cfg.logging.log_file))
    set_seed(cfg.seed)
    device = resolve_device(cfg.training.device)
    logger.info("Starting training on device=%s with config:\n%s", device, OmegaConf.to_yaml(cfg))

    wandb_run = None
    if cfg.logging.use_wandb:
        try:
            import wandb

            wandb_run = wandb.init(
                project=cfg.logging.wandb_project,
                config=OmegaConf.to_container(cfg, resolve=True),
            )
        except Exception as exc:
            logger.warning("W&B initialization skipped: %s", exc)

    raw_path = _to_abs(cfg.data.raw_path)
    df = load_raw_dataset(
        raw_path,
        sample_size_if_missing=cfg.data.sample_size_if_missing,
        seed=cfg.seed,
    )
    train_df, val_df, test_df = prepare_splits(
        df,
        test_size=cfg.data.test_size,
        val_size=cfg.data.val_size,
        seed=cfg.seed,
    )

    preprocessor = JobPostingPreprocessor(max_tfidf_features=cfg.data.max_tfidf_features)
    X_train = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)
    X_test = preprocessor.transform(test_df)

    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.float32)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.float32)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.float32)

    # Save reference split for Evidently monitoring
    ref_path = _to_abs(cfg.artifacts.reference_data_path)
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    train_df.head(min(500, len(train_df))).to_csv(ref_path, index=False)

    train_loader = DataLoader(
        JobPostingDataset(X_train, y_train),
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        drop_last=len(X_train) > cfg.training.batch_size,
    )
    val_loader = DataLoader(
        JobPostingDataset(X_val, y_val),
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
    )
    test_loader = DataLoader(
        JobPostingDataset(X_test, y_test),
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
    )

    pos_count = max(float(y_train.sum()), 1.0)
    neg_count = max(float(len(y_train) - pos_count), 1.0)
    pos_weight_val = min(neg_count / pos_count, float(cfg.training.pos_weight_cap))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=device))

    model = FakeJobClassifier(
        input_dim=X_train.shape[1],
        hidden_dims=list(cfg.model.hidden_dims),
        dropout=cfg.model.dropout,
        use_batch_norm=cfg.model.use_batch_norm,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )

    best_val_f1 = -1.0
    best_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * len(targets)
            seen += len(targets)

        train_loss = running_loss / max(seen, 1)
        val_loss, val_metrics = evaluate_loader(model, val_loader, criterion, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
        }
        history.append(row)
        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f | val_loss=%.4f | val_f1=%.4f | val_auc=%.4f",
            epoch,
            cfg.training.epochs,
            train_loss,
            val_loss,
            val_metrics["f1"],
            val_metrics["roc_auc"],
        )

        if wandb_run is not None:
            wandb_run.log(row)

        if val_metrics["f1"] >= best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_metrics = evaluate_loader(model, test_loader, criterion, device)
    logger.info("Test evaluation | loss=%.4f | metrics=%s", test_loss, test_metrics)

    model_path = _to_abs(cfg.artifacts.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": X_train.shape[1],
            "hidden_dims": list(cfg.model.hidden_dims),
            "dropout": float(cfg.model.dropout),
            "use_batch_norm": bool(cfg.model.use_batch_norm),
        },
        model_path,
    )
    preprocessor.save(_to_abs(cfg.artifacts.preprocessor_path))

    results = {
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "best_val_f1": best_val_f1,
        "input_dim": int(X_train.shape[1]),
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
    }
    metrics_path = _to_abs(cfg.artifacts.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    _save_training_curve(history, _to_abs("reports/figures/training_curve.png"))

    if wandb_run is not None:
        wandb_run.log({"test_f1": test_metrics["f1"], "test_roc_auc": test_metrics["roc_auc"]})
        wandb_run.finish()

    return results


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra entrypoint supporting optional cProfile bottleneck profiling."""
    if cfg.training.profile:
        profiler = cProfile.Profile()
        profiler.enable()
        run_training(cfg)
        profiler.disable()
        stats = pstats.Stats(profiler).sort_stats("cumtime")
        logger.info("Top 15 cumulative-time functions from cProfile:")
        stats.print_stats(15)
    else:
        run_training(cfg)


if __name__ == "__main__":
    main()
