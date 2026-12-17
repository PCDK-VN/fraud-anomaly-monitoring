from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

SENTINEL_MINUS_ONE_COLUMNS: tuple[str, ...] = (
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    num = pd.to_numeric(numerator, errors="coerce").astype(float)
    den = pd.to_numeric(denominator, errors="coerce").astype(float).replace(0.0, np.nan)
    return num / den


def prepare_inference_dataframe(
    records: list[dict[str, Any]],
    feature_columns: list[str],
) -> pd.DataFrame:
    """Transform raw request dicts into a DataFrame matching vw_fraud_features parity."""
    if not records:
        raise ValueError("records must not be empty")

    df = pd.DataFrame.from_records(records).copy()

    for col in SENTINEL_MINUS_ONE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace(-1, np.nan)

    df["velocity_ratio_6h_24h"] = _safe_ratio(df["velocity_6h"], df["velocity_24h"])
    df["velocity_ratio_24h_4w"] = _safe_ratio(df["velocity_24h"], df["velocity_4w"])
    df["credit_to_income_ratio"] = _safe_ratio(df["proposed_credit_limit"], df["income"])
    df["is_free_email_foreign"] = (
        (pd.to_numeric(df["email_is_free"], errors="coerce") == 1)
        & (pd.to_numeric(df["foreign_request"], errors="coerce") == 1)
    ).astype(int)

    missing_cols = [col for col in feature_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns for inference: {missing_cols}")

    return df[feature_columns]


@dataclass
class ChampionModelBundle:
    pipeline: Pipeline
    model_name: str
    mlflow_run_id: str
    threshold: float
    feature_columns: list[str]
    metadata: dict[str, Any]

    @classmethod
    def load(
        cls,
        pipeline_path: Path = DEFAULT_MODELS_DIR / "champion_pipeline.joblib",
        metadata_path: Path = DEFAULT_MODELS_DIR / "champion_metadata.json",
    ) -> ChampionModelBundle:
        if not pipeline_path.exists():
            raise FileNotFoundError(f"Champion pipeline not found at: {pipeline_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Champion metadata not found at: {metadata_path}")

        pipeline: Pipeline = joblib.load(pipeline_path)
        metadata: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))

        return cls(
            pipeline=pipeline,
            model_name=str(metadata["model_name"]),
            mlflow_run_id=str(metadata["mlflow_run_id"]),
            threshold=float(metadata["threshold"]),
            feature_columns=list(metadata["feature_columns"]),
            metadata=metadata,
        )

    def predict_probabilities(self, records: list[dict[str, Any]]) -> np.ndarray:
        df = prepare_inference_dataframe(records, self.feature_columns)
        if hasattr(self.pipeline, "predict_proba"):
            return np.asarray(self.pipeline.predict_proba(df)[:, 1], dtype=float)
        return np.asarray(-self.pipeline.decision_function(df), dtype=float)
