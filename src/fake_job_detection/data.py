"""Data loading, synthetic fallback generation, and feature preprocessing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]
CATEGORICAL_COLUMNS = ["employment_type", "required_experience", "required_education", "industry"]
BINARY_COLUMNS = ["telecommuting", "has_company_logo", "has_questions"]
TARGET_COLUMN = "fraudulent"

REQUIRED_COLUMNS = [
    "job_id",
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
    "fraudulent",
]


def generate_sample_dataset(output_path: Path, n_samples: int = 1200, seed: int = 42) -> Path:
    """Generate a realistic sample dataset matching the Kaggle fake_job_postings.csv schema.

    Used automatically when the full Kaggle CSV is not present locally (e.g., CI or quick demos).
    """
    rng = np.random.default_rng(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    real_titles = [
        "Software Engineer",
        "Data Analyst",
        "Product Manager",
        "Backend Python Developer",
        "DevOps Engineer",
        "QA Automation Specialist",
        "UX Designer",
        "Marketing Coordinator",
    ]
    fake_titles = [
        "Work From Home Data Entry Clerk - Earn $500/Day",
        "Urgent! Remote Administrative Assistant No Experience",
        "Mystery Shopper & Package Handler High Pay",
        "Online Typing Job Immediate Start Weekly Payout",
        "Home-Based Payroll Clerk - Instant Hire",
    ]
    real_profiles = [
        "We are an established technology company building enterprise cloud software since 2014.",
        "A mid-sized analytics firm helping retail teams optimize supply chain operations.",
        "Global fintech organization with offices in London, Berlin, and Istanbul.",
    ]
    fake_profiles = [
        "",
        "Fast-growing international group offering immediate remote income opportunities.",
    ]
    real_descriptions = [
        "Collaborate with cross-functional engineering teams to design, test, and deploy scalable APIs and data pipelines.",
        "Analyze customer metrics, build dashboards, and present weekly insights to product leadership.",
        "Maintain CI/CD workflows, monitor production services, and write automated integration tests.",
    ]
    fake_descriptions = [
        "Earn up to $4500 weekly working only 2 hours a day from home! No interview needed. Send bank details to register.",
        "Immediate start! Process daily payments and forward packages from your home address. Guaranteed bonus.",
        "No experience required! Click the link and pay a small onboarding fee for training materials.",
    ]
    employment_types = ["Full-time", "Part-time", "Contract", "Temporary", "Other"]
    experiences = ["Entry level", "Mid-Senior level", "Associate", "Internship", "Not Applicable"]
    educations = [
        "Bachelor's Degree",
        "Master's Degree",
        "High School or equivalent",
        "Unspecified",
    ]
    industries = [
        "Information Technology and Services",
        "Financial Services",
        "Marketing",
        "Logistics",
    ]

    rows: list[dict[str, Any]] = []
    for idx in range(1, n_samples + 1):
        is_fake = int(rng.random() < 0.12)
        if is_fake:
            title = str(rng.choice(fake_titles))
            company_profile = str(rng.choice(fake_profiles))
            description = str(rng.choice(fake_descriptions))
            requirements = "No prior experience. Must have personal bank account and smartphone."
            benefits = "High weekly cash payout, flexible hours, instant bonus."
            has_logo = int(rng.random() < 0.2)
            has_questions = int(rng.random() < 0.15)
            telecommuting = int(rng.random() < 0.75)
            salary = f"{int(rng.integers(60, 120))}000-{int(rng.integers(130, 220))}000"
        else:
            title = str(rng.choice(real_titles))
            company_profile = str(rng.choice(real_profiles))
            description = str(rng.choice(real_descriptions))
            requirements = "Bachelor degree in CS or related field, 2+ years Python/SQL experience."
            benefits = "Health insurance, 401k match, paid annual leave, learning budget."
            has_logo = int(rng.random() < 0.88)
            has_questions = int(rng.random() < 0.6)
            telecommuting = int(rng.random() < 0.15)
            salary = "50000-85000" if rng.random() < 0.4 else ""

        rows.append(
            {
                "job_id": idx,
                "title": title,
                "location": str(
                    rng.choice(
                        [
                            "US, NY, New York",
                            "GB, LND, London",
                            "TR, 34, Istanbul",
                            "DE, BE, Berlin",
                        ]
                    )
                ),
                "department": "Engineering" if not is_fake else "",
                "salary_range": salary,
                "company_profile": company_profile,
                "description": description,
                "requirements": requirements,
                "benefits": benefits,
                "telecommuting": telecommuting,
                "has_company_logo": has_logo,
                "has_questions": has_questions,
                "employment_type": str(rng.choice(employment_types)),
                "required_experience": str(rng.choice(experiences)),
                "required_education": str(rng.choice(educations)),
                "industry": str(rng.choice(industries)),
                "function": "Information Technology" if not is_fake else "Administrative",
                "fraudulent": is_fake,
            }
        )

    df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    df.to_csv(output_path, index=False)
    logger.info("Generated fallback sample dataset at %s (%d rows)", output_path, len(df))
    return output_path


def load_raw_dataset(
    raw_path: str | Path, sample_size_if_missing: int = 1200, seed: int = 42
) -> pd.DataFrame:
    """Load the Kaggle fake job postings CSV, or generate a sample CSV if missing."""
    path = Path(raw_path)
    if not path.exists():
        logger.warning(
            "Dataset not found at %s. Generating synthetic sample dataset for out-of-the-box execution.",
            path,
        )
        generate_sample_dataset(path, n_samples=sample_size_if_missing, seed=seed)

    df = pd.read_csv(path)
    logger.info("Loaded dataset from %s with shape %s", path, df.shape)
    return df


def build_combined_text(df: pd.DataFrame) -> pd.Series:
    """Concatenate key text fields into a single normalized text column."""
    parts = [df[col].fillna("").astype(str) if col in df.columns else "" for col in TEXT_COLUMNS]
    combined = parts[0]
    for part in parts[1:]:
        combined = combined + " " + part
    return combined.str.strip()


def extract_engineered_features(df: pd.DataFrame) -> np.ndarray:
    """Extract numeric metadata signals (text length, missing profile, salary flag, binary flags)."""
    text_series = build_combined_text(df)
    has_profile = (
        df.get("company_profile", pd.Series([""] * len(df))).fillna("").str.len() > 0
    ).astype(float)
    has_salary = (
        df.get("salary_range", pd.Series([""] * len(df))).fillna("").str.len() > 0
    ).astype(float)
    text_len = np.log1p(text_series.str.len().to_numpy(dtype=np.float32))

    binary_cols = []
    for col in BINARY_COLUMNS:
        if col in df.columns:
            binary_cols.append(df[col].fillna(0).astype(float).to_numpy())
        else:
            binary_cols.append(np.zeros(len(df), dtype=np.float32))

    features = np.column_stack(
        [text_len, has_profile.to_numpy(), has_salary.to_numpy(), *binary_cols]
    )
    return features.astype(np.float32)


class JobPostingPreprocessor:
    """Fits and transforms text + categorical + engineered features into dense float32 arrays."""

    def __init__(self, max_tfidf_features: int = 1500) -> None:
        self.max_tfidf_features = max_tfidf_features
        self.tfidf = TfidfVectorizer(
            max_features=max_tfidf_features,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.scaler = StandardScaler()
        self.is_fitted = False

    def _prepare_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        cat_df = pd.DataFrame(index=df.index)
        for col in CATEGORICAL_COLUMNS:
            if col in df.columns:
                cat_df[col] = df[col].fillna("Missing").astype(str)
            else:
                cat_df[col] = "Missing"
        return cat_df

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        text_mat = self.tfidf.fit_transform(build_combined_text(df))
        cat_mat = self.ohe.fit_transform(self._prepare_categoricals(df))
        num_mat = self.scaler.fit_transform(extract_engineered_features(df))
        combined = sparse.hstack([text_mat, cat_mat, sparse.csr_matrix(num_mat)]).toarray()
        self.is_fitted = True
        return combined.astype(np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("JobPostingPreprocessor must be fitted before calling transform().")
        text_mat = self.tfidf.transform(build_combined_text(df))
        cat_mat = self.ohe.transform(self._prepare_categoricals(df))
        num_mat = self.scaler.transform(extract_engineered_features(df))
        combined = sparse.hstack([text_mat, cat_mat, sparse.csr_matrix(num_mat)]).toarray()
        return combined.astype(np.float32)

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)

    @classmethod
    def load(cls, path: str | Path) -> JobPostingPreprocessor:
        return joblib.load(path)


class JobPostingDataset(Dataset):
    """PyTorch Dataset wrapping preprocessed job posting feature vectors and labels."""

    def __init__(self, features: np.ndarray, labels: np.ndarray | None = None) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32) if labels is not None else None

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if self.labels is not None:
            return self.features[idx], self.labels[idx]
        return self.features[idx]


def prepare_splits(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into stratified train, validation, and test DataFrames."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in dataset.")

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[TARGET_COLUMN],
    )
    relative_val = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val,
        random_state=seed,
        stratify=train_val_df[TARGET_COLUMN],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )
