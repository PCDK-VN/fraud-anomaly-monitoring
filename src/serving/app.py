from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import psycopg
from fastapi import FastAPI, HTTPException, Request

from src.config import Settings, get_settings
from src.serving.model_loader import ChampionModelBundle
from src.serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    FraudApplicationRequest,
    HealthResponse,
    PredictionResponse,
)

logger = logging.getLogger(__name__)


def log_predictions_to_db(settings: Settings, rows: list[dict[str, Any]]) -> None:
    """Persist prediction audit rows into PostgreSQL prediction_logs in one transaction."""
    if not rows:
        return

    insert_sql = """
        INSERT INTO prediction_logs (
            model_version,
            month,
            payload,
            fraud_probability,
            is_fraud_pred,
            threshold_used
        )
        VALUES (%s, %s, %s::jsonb, %s, %s, %s);
    """
    params = [
        (
            row["model_version"],
            row["month"],
            json.dumps(row["payload"]),
            row["fraud_probability"],
            row["is_fraud_pred"],
            row["threshold_used"],
        )
        for row in rows
    ]

    with psycopg.connect(settings.psycopg_url) as conn:
        with conn.cursor() as cur:
            cur.executemany(insert_sql, params)
        conn.commit()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.settings = settings
    app.state.model_bundle = ChampionModelBundle.load()
    logger.info(
        "Loaded champion model '%s' (run_id=%s, threshold=%.6f)",
        app.state.model_bundle.model_name,
        app.state.model_bundle.mlflow_run_id,
        app.state.model_bundle.threshold,
    )
    yield


app = FastAPI(
    title="Fraud Anomaly Monitoring API",
    version="0.1.0",
    lifespan=lifespan,
)


def _get_bundle(request: Request) -> ChampionModelBundle:
    bundle: ChampionModelBundle | None = getattr(request.app.state, "model_bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Champion model is not loaded")
    return bundle


def _get_settings(request: Request) -> Settings:
    settings: Settings | None = getattr(request.app.state, "settings", None)
    return settings if settings is not None else get_settings()


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    bundle = getattr(request.app.state, "model_bundle", None)
    if bundle is None:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            model_name="",
            mlflow_run_id="",
            threshold=0.0,
        )
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=bundle.model_name,
        mlflow_run_id=bundle.mlflow_run_id,
        threshold=bundle.threshold,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: FraudApplicationRequest, request: Request) -> PredictionResponse:
    bundle = _get_bundle(request)
    settings = _get_settings(request)

    record = payload.model_dump()
    prob = float(bundle.predict_probabilities([record])[0])
    is_fraud = int(prob >= bundle.threshold)

    log_predictions_to_db(
        settings,
        [
            {
                "model_version": f"{bundle.model_name}:{bundle.mlflow_run_id}",
                "month": payload.month,
                "payload": record,
                "fraud_probability": prob,
                "is_fraud_pred": is_fraud,
                "threshold_used": bundle.threshold,
            }
        ],
    )

    return PredictionResponse(
        fraud_probability=prob,
        is_fraud_pred=is_fraud,
        threshold_used=bundle.threshold,
        model_name=bundle.model_name,
        mlflow_run_id=bundle.mlflow_run_id,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    batch_request: BatchPredictionRequest,
    request: Request,
) -> BatchPredictionResponse:
    bundle = _get_bundle(request)
    settings = _get_settings(request)

    records = [item.model_dump() for item in batch_request.records]
    probs = bundle.predict_probabilities(records)

    predictions: list[PredictionResponse] = []
    db_rows: list[dict[str, Any]] = []
    model_version = f"{bundle.model_name}:{bundle.mlflow_run_id}"

    for item, record, prob_raw in zip(batch_request.records, records, probs, strict=True):
        prob = float(prob_raw)
        is_fraud = int(prob >= bundle.threshold)
        predictions.append(
            PredictionResponse(
                fraud_probability=prob,
                is_fraud_pred=is_fraud,
                threshold_used=bundle.threshold,
                model_name=bundle.model_name,
                mlflow_run_id=bundle.mlflow_run_id,
            )
        )
        db_rows.append(
            {
                "model_version": model_version,
                "month": item.month,
                "payload": record,
                "fraud_probability": prob,
                "is_fraud_pred": is_fraud,
                "threshold_used": bundle.threshold,
            }
        )

    log_predictions_to_db(settings, db_rows)
    return BatchPredictionResponse(predictions=predictions, count=len(predictions))
