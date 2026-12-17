from __future__ import annotations

import argparse
import inspect
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sqlalchemy import create_engine

from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Settings, get_settings
from src.features.preprocessor import FEATURE_COLUMNS, build_preprocessor
from src.training.metrics import evaluate_scores, find_threshold_for_max_fpr

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

MODELS_DIR = PROJECT_ROOT / "models"


@dataclass
class RunResult:
    model_name: str
    run_id: str
    pipeline: Pipeline
    threshold: float
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]


def load_feature_view(settings: Settings) -> pd.DataFrame:
    logger.info("Loading vw_fraud_features from PostgreSQL...")
    engine = create_engine(settings.sqlalchemy_url)
    try:
        df = pd.read_sql("SELECT * FROM vw_fraud_features", engine)
    finally:
        engine.dispose()

    logger.info("Loaded %d rows and %d columns from vw_fraud_features", len(df), df.shape[1])
    return df


def temporal_split(
    df: pd.DataFrame,
    settings: Settings,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    time_col = settings.data.time_col
    train_months = set(settings.split.train_months)
    val_months = set(settings.split.val_months)
    test_months = set(settings.split.test_months)

    assert train_months.isdisjoint(val_months), "Overlap detected between train and val months"
    assert train_months.isdisjoint(test_months), "Overlap detected between train and test months"
    assert val_months.isdisjoint(test_months), "Overlap detected between val and test months"

    train_df = df[df[time_col].isin(train_months)].copy()
    val_df = df[df[time_col].isin(val_months)].copy()
    test_df = df[df[time_col].isin(test_months)].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"One or more temporal splits are empty: "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

    assert set(train_df[time_col].unique()).isdisjoint(set(val_df[time_col].unique()))
    assert set(train_df[time_col].unique()).isdisjoint(set(test_df[time_col].unique()))
    assert set(val_df[time_col].unique()).isdisjoint(set(test_df[time_col].unique()))

    logger.info(
        "Temporal split complete | train=%d (months=%s) | val=%d (months=%s) | test=%d (months=%s)",
        len(train_df),
        sorted(train_months),
        len(val_df),
        sorted(val_months),
        len(test_df),
        sorted(test_months),
    )
    return train_df, val_df, test_df


def _log_sklearn_pipeline(pipeline: Pipeline) -> None:
    sig_params = inspect.signature(mlflow.sklearn.log_model).parameters
    if "name" in sig_params:
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            serialization_format="cloudpickle",
        )
    else:
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            serialization_format="cloudpickle",
        )


def _log_run_artifacts(
    model_name: str,
    pipeline: Pipeline,
    params: dict[str, Any],
    threshold: float,
    max_fpr: float,
    val_metrics: dict[str, float],
    test_metrics: dict[str, float],
) -> str:
    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_params(params)
        mlflow.log_param("calibrated_threshold", round(threshold, 8))
        mlflow.log_metric("threshold", threshold)

        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        mlflow.log_dict(
            {
                "model_name": model_name,
                "threshold": threshold,
                "max_fpr": max_fpr,
                "calibration_split": "val",
            },
            artifact_file="threshold.json",
        )
        _log_sklearn_pipeline(pipeline)
        return run.info.run_id


def train_isolation_forest(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    settings: Settings,
) -> RunResult:
    target_col = settings.data.target_col
    max_fpr = settings.training.max_fpr
    random_state = settings.data.random_state

    non_fraud_train = train_df[train_df[target_col] == 0]
    x_train_normal = non_fraud_train[FEATURE_COLUMNS]
    x_val, y_val = val_df[FEATURE_COLUMNS], val_df[target_col].to_numpy()
    x_test, y_test = test_df[FEATURE_COLUMNS], test_df[target_col].to_numpy()

    model_params = {
        "model_type": "IsolationForest",
        "n_estimators": 200,
        "contamination": "auto",
        "random_state": random_state,
        "fit_subset": "train_non_fraud_only",
        "max_fpr": max_fpr,
        "train_rows": len(x_train_normal),
    }

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                IsolationForest(
                    n_estimators=200,
                    contamination="auto",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    logger.info(
        "Training isolation_forest_baseline on %d non-fraud rows...", len(x_train_normal)
    )
    pipeline.fit(x_train_normal)

    val_scores = -pipeline.decision_function(x_val)
    test_scores = -pipeline.decision_function(x_test)

    threshold = find_threshold_for_max_fpr(y_val, val_scores, max_fpr=max_fpr)
    val_metrics = evaluate_scores(y_val, val_scores, threshold=threshold)
    test_metrics = evaluate_scores(y_test, test_scores, threshold=threshold)

    run_id = _log_run_artifacts(
        model_name="isolation_forest_baseline",
        pipeline=pipeline,
        params=model_params,
        threshold=threshold,
        max_fpr=max_fpr,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )
    logger.info(
        "Logged isolation_forest_baseline (run_id=%s) | val_pr_auc=%.4f | test_pr_auc=%.4f",
        run_id,
        val_metrics["pr_auc"],
        test_metrics["pr_auc"],
    )
    return RunResult(
        model_name="isolation_forest_baseline",
        run_id=run_id,
        pipeline=pipeline,
        threshold=threshold,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )


def train_lightgbm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    settings: Settings,
) -> RunResult:
    target_col = settings.data.target_col
    max_fpr = settings.training.max_fpr
    random_state = settings.data.random_state

    x_train, y_train = train_df[FEATURE_COLUMNS], train_df[target_col].to_numpy()
    x_val, y_val = val_df[FEATURE_COLUMNS], val_df[target_col].to_numpy()
    x_test, y_test = test_df[FEATURE_COLUMNS], test_df[target_col].to_numpy()

    model_params = {
        "model_type": "LGBMClassifier",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "class_weight": "balanced",
        "random_state": random_state,
        "max_fpr": max_fpr,
        "train_rows": len(x_train),
    }

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    num_leaves=31,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )

    logger.info("Training lightgbm_champion on %d full train rows...", len(x_train))
    pipeline.fit(x_train, y_train)

    val_scores = np.asarray(pipeline.predict_proba(x_val)[:, 1], dtype=float)
    test_scores = np.asarray(pipeline.predict_proba(x_test)[:, 1], dtype=float)

    threshold = find_threshold_for_max_fpr(y_val, val_scores, max_fpr=max_fpr)
    val_metrics = evaluate_scores(y_val, val_scores, threshold=threshold)
    test_metrics = evaluate_scores(y_test, test_scores, threshold=threshold)

    run_id = _log_run_artifacts(
        model_name="lightgbm_champion",
        pipeline=pipeline,
        params=model_params,
        threshold=threshold,
        max_fpr=max_fpr,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )
    logger.info(
        "Logged lightgbm_champion (run_id=%s) | val_pr_auc=%.4f | test_pr_auc=%.4f",
        run_id,
        val_metrics["pr_auc"],
        test_metrics["pr_auc"],
    )
    return RunResult(
        model_name="lightgbm_champion",
        run_id=run_id,
        pipeline=pipeline,
        threshold=threshold,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )


def export_champion(
    champion: RunResult,
    max_fpr: float,
    output_dir: Path = MODELS_DIR,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = output_dir / "champion_pipeline.joblib"
    metadata_path = output_dir / "champion_metadata.json"

    joblib.dump(champion.pipeline, pipeline_path)

    metadata = {
        "model_name": champion.model_name,
        "mlflow_run_id": champion.run_id,
        "threshold": champion.threshold,
        "max_fpr": max_fpr,
        "feature_columns": FEATURE_COLUMNS,
        "test_metrics": champion.test_metrics,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Exported champion pipeline to %s", pipeline_path)
    logger.info("Exported champion metadata to %s", metadata_path)
    return pipeline_path, metadata_path


def print_test_comparison(results: list[RunResult]) -> None:
    metrics_to_show = [
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "fpr",
        "recall_at_1pct_fpr",
        "recall_at_5pct_fpr",
    ]
    headers = ["Metric (Test Month 6)", *[r.model_name for r in results]]
    rows = [
        [metric, *[f"{r.test_metrics[metric]:.4f}" for r in results]]
        for metric in metrics_to_show
    ]
    rows.append(["calibrated_threshold", *[f"{r.threshold:.6f}" for r in results]])

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)) + " |"
    data_lines = [
        "| " + " | ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)) + " |"
        for row in rows
    ]
    print("\n=== Test Split (Month 6) Model Comparison ===")
    print("\n".join([sep, header_line, sep, *data_lines, sep]))


def run_training(settings: Settings) -> RunResult:
    df = load_feature_view(settings)
    train_df, val_df, test_df = temporal_split(df, settings)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.training.experiment_name)
    logger.info(
        "MLflow configured | uri=%s | experiment=%s",
        settings.mlflow_tracking_uri,
        settings.training.experiment_name,
    )

    iso_result = train_isolation_forest(train_df, val_df, test_df, settings)
    lgbm_result = train_lightgbm(train_df, val_df, test_df, settings)

    results = [iso_result, lgbm_result]
    print_test_comparison(results)

    champion = max(results, key=lambda r: r.val_metrics["pr_auc"])
    logger.info(
        "Selected champion by val_pr_auc: %s (val_pr_auc=%.4f)",
        champion.model_name,
        champion.val_metrics["pr_auc"],
    )
    export_champion(champion=champion, max_fpr=settings.training.max_fpr)
    return champion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run leakage-free fraud training pipeline and log to MLflow."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to YAML configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings(args.config)
    run_training(settings)


if __name__ == "__main__":
    main()
