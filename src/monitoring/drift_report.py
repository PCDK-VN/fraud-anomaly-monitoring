from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandas.core.dtypes.common as _pdc
import psycopg
from sqlalchemy import create_engine

if not hasattr(_pdc, "infer_dtype_from_object"):
    _pdc.infer_dtype_from_object = lambda dtype: _pdc.pandas_dtype(dtype).type  # type: ignore[attr-defined]

from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Settings, get_settings
from src.data.quality import format_table
from src.features.preprocessor import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.serving.model_loader import (
    ChampionModelBundle,
    prepare_inference_dataframe,
)
from src.training.metrics import evaluate_scores

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

REPORTS_DRIFT_DIR = PROJECT_ROOT / "reports" / "drift"
PREDICTION_SCORE_COL = "fraud_probability"


def _align_analysis_dtypes(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    aligned = df.copy()
    for col in [*NUMERIC_FEATURES, PREDICTION_SCORE_COL]:
        if col in aligned.columns:
            aligned[col] = pd.to_numeric(aligned[col], errors="coerce").astype(float)
    for col in CATEGORICAL_FEATURES:
        if col in aligned.columns:
            aligned[col] = aligned[col].astype(str)
    return aligned[[*feature_columns, PREDICTION_SCORE_COL]]


def load_reference_dataset(
    settings: Settings,
    bundle: ChampionModelBundle,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    ref_months = settings.split.test_months
    months_csv = ", ".join(str(int(m)) for m in ref_months)
    query = f"""
        SELECT *
        FROM vw_fraud_features
        WHERE month IN ({months_csv})
        ORDER BY application_id ASC
    """
    logger.info("Loading reference dataset (months=%s) from vw_fraud_features...", ref_months)
    engine = create_engine(settings.sqlalchemy_url)
    try:
        ref_raw = pd.read_sql(query, engine)
    finally:
        engine.dispose()

    if ref_raw.empty:
        raise RuntimeError(f"Reference dataset is empty for test_months={ref_months}")

    ref_features = ref_raw[bundle.feature_columns].copy()
    if hasattr(bundle.pipeline, "predict_proba"):
        ref_probs = np.asarray(bundle.pipeline.predict_proba(ref_features)[:, 1], dtype=float)
    else:
        ref_probs = np.asarray(-bundle.pipeline.decision_function(ref_features), dtype=float)

    ref_preds = (ref_probs >= bundle.threshold).astype(int)
    ref_y_true = ref_raw[settings.data.target_col].to_numpy(dtype=int)

    ref_analysis = ref_features.copy()
    ref_analysis[PREDICTION_SCORE_COL] = ref_probs
    ref_analysis = _align_analysis_dtypes(ref_analysis, bundle.feature_columns)

    logger.info("Loaded and scored %d reference rows", len(ref_analysis))
    return ref_analysis, ref_y_true, ref_probs, ref_preds


def load_current_logged_dataset(
    settings: Settings,
    bundle: ChampionModelBundle,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    prod_months = settings.split.prod_months
    query = """
        SELECT payload, fraud_probability, is_fraud_pred
        FROM prediction_logs
        WHERE month = ANY(%s)
        ORDER BY log_id ASC
    """
    logger.info(
        "Loading current production dataset (months=%s) from prediction_logs...",
        prod_months,
    )
    with psycopg.connect(settings.psycopg_url) as conn, conn.cursor() as cur:
        cur.execute(query, [prod_months])
        rows = cur.fetchall()

    if not rows:
        raise RuntimeError(
            f"No logged predictions found in prediction_logs for prod_months={prod_months}. "
            "Run `python -m src.monitoring.simulate_traffic` first."
        )

    payloads: list[dict[str, Any]] = [
        row[0] if isinstance(row[0], dict) else json.loads(row[0]) for row in rows
    ]
    cur_probs = np.asarray([float(row[1]) for row in rows], dtype=float)
    cur_preds = np.asarray([int(row[2]) for row in rows], dtype=int)

    cur_features = prepare_inference_dataframe(payloads, bundle.feature_columns)
    cur_analysis = cur_features.copy()
    cur_analysis[PREDICTION_SCORE_COL] = cur_probs
    cur_analysis = _align_analysis_dtypes(cur_analysis, bundle.feature_columns)

    logger.info("Loaded and prepared %d current logged rows", len(cur_analysis))
    return cur_analysis, cur_probs, cur_preds


def load_delayed_prod_ground_truth(
    settings: Settings,
    bundle: ChampionModelBundle,
    logged_probs: np.ndarray,
    logged_preds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prod_months = settings.split.prod_months
    with psycopg.connect(settings.psycopg_url) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT fraud_bool
            FROM raw_applications
            WHERE month = ANY(%s)
            ORDER BY application_id ASC
            """,
            [prod_months],
        )
        actual_rows = cur.fetchall()

    all_actuals = np.asarray([int(r[0]) for r in actual_rows], dtype=int)
    if len(logged_probs) <= len(all_actuals):
        return all_actuals[: len(logged_probs)], logged_probs, logged_preds

    logger.warning(
        "prediction_logs count (%d) exceeds raw_applications prod count (%d) "
        "(multiple runs without --reset-logs). Scoring distinct month %s rows for ground-truth table.",
        len(logged_probs),
        len(all_actuals),
        prod_months,
    )
    months_csv = ", ".join(str(int(m)) for m in prod_months)
    engine = create_engine(settings.sqlalchemy_url)
    try:
        prod_df = pd.read_sql(
            f"SELECT * FROM vw_fraud_features WHERE month IN ({months_csv}) ORDER BY application_id ASC",
            engine,
        )
    finally:
        engine.dispose()

    prod_features = prod_df[bundle.feature_columns]
    if hasattr(bundle.pipeline, "predict_proba"):
        probs = np.asarray(bundle.pipeline.predict_proba(prod_features)[:, 1], dtype=float)
    else:
        probs = np.asarray(-bundle.pipeline.decision_function(prod_features), dtype=float)
    preds = (probs >= bundle.threshold).astype(int)
    y_true = prod_df[settings.data.target_col].to_numpy(dtype=int)
    return y_true, probs, preds


def _parse_evidently_drift(
    snapshot_dict: dict[str, Any],
    total_columns: int,
    drift_share_threshold: float,
) -> dict[str, Any]:
    drifted_count_reported: int | None = None
    drift_share_reported: float | None = None
    drifted_columns: list[dict[str, Any]] = []
    prediction_drift_detected = False

    for metric in snapshot_dict.get("metrics", []):
        config = metric.get("config", {})
        metric_type = str(config.get("type", ""))
        value = metric.get("value")

        if metric_type.endswith("DriftedColumnsCount") and isinstance(value, dict):
            drifted_count_reported = round(float(value.get("count", 0)))
            drift_share_reported = float(value.get("share", 0.0))
        elif metric_type.endswith("ValueDrift"):
            col = str(config.get("column", ""))
            method = str(config.get("method", ""))
            stat_threshold = float(config.get("threshold", 0.05))
            score = float(value)

            is_pvalue = "p_value" in method.lower() or "p-value" in method.lower()
            is_drifted = (score < stat_threshold) if is_pvalue else (score >= stat_threshold)

            if col == PREDICTION_SCORE_COL:
                prediction_drift_detected = bool(is_drifted)

            if is_drifted:
                severity = (stat_threshold - score) / max(stat_threshold, 1e-12) if is_pvalue else (
                    score / max(stat_threshold, 1e-12)
                )
                drifted_columns.append(
                    {
                        "column": col,
                        "method": method,
                        "score": round(score, 6),
                        "threshold": stat_threshold,
                        "_severity": severity,
                    }
                )

    drifted_columns.sort(key=lambda item: float(item["_severity"]), reverse=True)
    for item in drifted_columns:
        item.pop("_severity", None)

    drifted_count = (
        drifted_count_reported if drifted_count_reported is not None else len(drifted_columns)
    )
    drift_share = (
        drift_share_reported
        if drift_share_reported is not None
        else (drifted_count / total_columns if total_columns > 0 else 0.0)
    )
    alert_triggered = bool(drift_share >= drift_share_threshold)

    return {
        "drifted_columns_count": drifted_count,
        "drift_share": round(drift_share, 6),
        "alert_triggered": alert_triggered,
        "prediction_drift_detected": prediction_drift_detected,
        "drifted_columns": drifted_columns,
    }


def run_drift_monitoring(
    settings: Settings,
    output_dir: Path = REPORTS_DRIFT_DIR,
) -> dict[str, Any]:
    bundle = ChampionModelBundle.load()
    ref_df, ref_y_true, ref_probs, ref_preds = load_reference_dataset(settings, bundle)
    cur_df, cur_probs, cur_preds = load_current_logged_dataset(settings, bundle)

    analysis_columns = [*bundle.feature_columns, PREDICTION_SCORE_COL]
    drift_share_threshold = settings.monitoring.drift_share_threshold

    logger.info(
        "Running Evidently DataDriftPreset across %d columns (drift_share_threshold=%.2f)...",
        len(analysis_columns),
        drift_share_threshold,
    )
    report = Report(
        [
            DataDriftPreset(
                columns=analysis_columns,
                drift_share=drift_share_threshold,
            )
        ]
    )
    snapshot = report.run(current_data=cur_df, reference_data=ref_df)

    output_dir.mkdir(parents=True, exist_ok=True)
    html_path = output_dir / "data_drift_report.html"
    json_path = output_dir / "drift_summary.json"

    snapshot.save_html(str(html_path))
    parsed = _parse_evidently_drift(
        snapshot_dict=snapshot.dict(),
        total_columns=len(analysis_columns),
        drift_share_threshold=drift_share_threshold,
    )

    summary: dict[str, Any] = {
        "reference_rows": len(ref_df),
        "current_rows": len(cur_df),
        "total_columns_analyzed": len(analysis_columns),
        "drifted_columns_count": parsed["drifted_columns_count"],
        "drift_share": parsed["drift_share"],
        "drift_share_threshold": drift_share_threshold,
        "alert_triggered": parsed["alert_triggered"],
        "prediction_drift_detected": parsed["prediction_drift_detected"],
        "drifted_columns": parsed["drifted_columns"],
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved interactive HTML drift report to %s", html_path)
    logger.info("Saved structured JSON drift summary to %s", json_path)

    # Terminal Report 1: Drift Summary
    print("\n=== Evidently Data & Prediction Drift Summary ===")
    print(f"Reference Rows (Month {settings.split.test_months}) : {summary['reference_rows']}")
    print(f"Current Rows   (Month {settings.split.prod_months}) : {summary['current_rows']}")
    print(
        f"Drifted Columns             : {summary['drifted_columns_count']} / "
        f"{summary['total_columns_analyzed']} ({100.0 * summary['drift_share']:.2f}%)"
    )
    print(f"Drift Share Threshold       : {100.0 * drift_share_threshold:.2f}%")
    print(f"Dataset Drift Alert         : {'TRIGGERED' if summary['alert_triggered'] else 'OK'}")
    print(
        f"Prediction Drift Detected   : "
        f"{'YES' if summary['prediction_drift_detected'] else 'NO'}"
    )

    # Terminal Report 2: Top Drifted Features
    top_drifted = summary["drifted_columns"][:10]
    print("\n=== Top Drifted Columns (Reference vs Production) ===")
    if top_drifted:
        drift_rows = [
            (item["column"], item["method"], f"{item['score']:.6f}", f"{item['threshold']:.4f}")
            for item in top_drifted
        ]
        print(format_table(["Column", "Method", "Drift Score", "Threshold"], drift_rows))
    else:
        print("No individual columns exceeded their statistical drift threshold.")

    # Terminal Report 3: Delayed Ground-Truth Evaluation
    prod_y_true, prod_probs_eval, prod_preds_eval = load_delayed_prod_ground_truth(
        settings=settings,
        bundle=bundle,
        logged_probs=cur_probs,
        logged_preds=cur_preds,
    )
    ref_metrics = evaluate_scores(ref_y_true, ref_probs, threshold=bundle.threshold)
    prod_metrics = evaluate_scores(prod_y_true, prod_probs_eval, threshold=bundle.threshold)

    ref_alert_rate = 100.0 * float(np.mean(ref_preds))
    prod_alert_rate = 100.0 * float(np.mean(prod_preds_eval))

    perf_rows = [
        ("PR-AUC", f"{ref_metrics['pr_auc']:.4f}", f"{prod_metrics['pr_auc']:.4f}"),
        ("Precision", f"{ref_metrics['precision']:.4f}", f"{prod_metrics['precision']:.4f}"),
        ("Recall", f"{ref_metrics['recall']:.4f}", f"{prod_metrics['recall']:.4f}"),
        ("FPR", f"{ref_metrics['fpr']:.4f}", f"{prod_metrics['fpr']:.4f}"),
        ("Alert Rate (%)", f"{ref_alert_rate:.2f}%", f"{prod_alert_rate:.2f}%"),
    ]
    print("\n=== Delayed Ground-Truth Performance (Month 6 Test vs Month 7 Prod) ===")
    print(format_table(["Metric", "Month 6 (Reference)", "Month 7 (Production)"], perf_rows))

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Evidently AI Data & Prediction Drift reports (HTML + JSON)."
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
    run_drift_monitoring(settings=settings)


if __name__ == "__main__":
    main()
