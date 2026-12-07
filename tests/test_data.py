"""Unit tests for data loading, fallback generation, and feature preprocessing."""

from __future__ import annotations

from pathlib import Path

from fake_job_detection.data import (
    REQUIRED_COLUMNS,
    JobPostingDataset,
    JobPostingPreprocessor,
    load_raw_dataset,
    prepare_splits,
)


def test_load_raw_dataset_creates_valid_fallback(tmp_path: Path) -> None:
    csv_path = tmp_path / "fake_job_postings.csv"
    df = load_raw_dataset(csv_path, sample_size_if_missing=120, seed=42)

    assert csv_path.exists()
    assert len(df) == 120
    assert list(df.columns) == REQUIRED_COLUMNS
    assert set(df["fraudulent"].unique()).issubset({0, 1})


def test_preprocessor_fit_transform_and_save_load(tmp_path: Path) -> None:
    csv_path = tmp_path / "fake_job_postings.csv"
    df = load_raw_dataset(csv_path, sample_size_if_missing=100, seed=42)
    train_df, val_df, test_df = prepare_splits(df, test_size=0.2, val_size=0.1, seed=42)

    preprocessor = JobPostingPreprocessor(max_tfidf_features=200)
    X_train = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)
    X_test = preprocessor.transform(test_df)

    assert X_train.shape[0] == len(train_df)
    assert X_val.shape[1] == X_train.shape[1]
    assert X_test.shape[1] == X_train.shape[1]

    saved_path = tmp_path / "preprocessor.joblib"
    preprocessor.save(saved_path)
    loaded = JobPostingPreprocessor.load(saved_path)
    X_val_loaded = loaded.transform(val_df)
    assert X_val_loaded.shape == X_val.shape


def test_torch_dataset_length_and_item(tmp_path: Path) -> None:
    df = load_raw_dataset(tmp_path / "fake_job_postings.csv", sample_size_if_missing=60, seed=7)
    preprocessor = JobPostingPreprocessor(max_tfidf_features=100)
    features = preprocessor.fit_transform(df)
    labels = df["fraudulent"].to_numpy()

    dataset = JobPostingDataset(features, labels)
    assert len(dataset) == 60
    x_0, y_0 = dataset[0]
    assert x_0.shape[0] == features.shape[1]
    assert y_0.item() in (0.0, 1.0)
