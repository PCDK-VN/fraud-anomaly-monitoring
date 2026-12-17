from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

import src.serving.app as serving_app
from src.features.preprocessor import FEATURE_COLUMNS, build_preprocessor
from src.serving.model_loader import ChampionModelBundle, prepare_inference_dataframe
from src.serving.schemas import FraudApplicationRequest


def _sample_payload(**overrides: Any) -> dict[str, Any]:
    example = FraudApplicationRequest.model_config["json_schema_extra"]["example"]
    assert isinstance(example, dict)
    payload = dict(example)
    payload.update(overrides)
    return payload


def _build_dummy_bundle() -> ChampionModelBundle:
    rng = np.random.default_rng(7)
    records: list[dict[str, Any]] = []
    labels: list[int] = []
    for i in range(60):
        is_fraud = int(i % 6 == 0)
        records.append(
            _sample_payload(
                income=float(rng.uniform(0.1, 0.9)),
                credit_risk_score=int(rng.integers(60, 280)),
                prev_address_months_count=-1 if i % 3 == 0 else int(rng.integers(5, 60)),
            )
        )
        labels.append(is_fraud)

    x_train = prepare_inference_dataframe(records, FEATURE_COLUMNS)
    y_train = np.asarray(labels, dtype=int)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", LGBMClassifier(n_estimators=10, random_state=42, verbose=-1)),
        ]
    )
    pipeline.fit(x_train, y_train)

    return ChampionModelBundle(
        pipeline=pipeline,
        model_name="lightgbm_champion_test",
        mlflow_run_id="test-run-1234",
        threshold=0.5,
        feature_columns=FEATURE_COLUMNS,
        metadata={"model_name": "lightgbm_champion_test"},
    )


@pytest.fixture()
def api_client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, list[list[dict[str, Any]]]]:
    logged_batches: list[list[dict[str, Any]]] = []

    def _fake_log_predictions(_settings: Any, rows: list[dict[str, Any]]) -> None:
        logged_batches.append(rows)

    monkeypatch.setattr(serving_app, "log_predictions_to_db", _fake_log_predictions)

    original_bundle = getattr(serving_app.app.state, "model_bundle", None)
    original_settings = getattr(serving_app.app.state, "settings", None)
    serving_app.app.state.model_bundle = _build_dummy_bundle()
    serving_app.app.state.settings = object()

    client = TestClient(serving_app.app)
    try:
        yield client, logged_batches
    finally:
        serving_app.app.state.model_bundle = original_bundle
        serving_app.app.state.settings = original_settings


def test_health_endpoint(api_client: tuple[TestClient, list[list[dict[str, Any]]]]) -> None:
    client, _ = api_client
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "lightgbm_champion_test"
    assert body["mlflow_run_id"] == "test-run-1234"
    assert body["threshold"] == 0.5


def test_predict_valid_payload(api_client: tuple[TestClient, list[list[dict[str, Any]]]]) -> None:
    client, logged_batches = api_client
    response = client.post("/predict", json=_sample_payload(month=7))

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["is_fraud_pred"] in (0, 1)
    assert body["threshold_used"] == 0.5
    assert body["model_name"] == "lightgbm_champion_test"
    assert body["mlflow_run_id"] == "test-run-1234"

    assert len(logged_batches) == 1
    assert len(logged_batches[0]) == 1
    assert logged_batches[0][0]["month"] == 7


def test_predict_invalid_payload_returns_422(
    api_client: tuple[TestClient, list[list[dict[str, Any]]]],
) -> None:
    client, logged_batches = api_client
    bad_payload = _sample_payload()
    bad_payload.pop("income")
    bad_payload["customer_age"] = "not-an-int"

    response = client.post("/predict", json=bad_payload)

    assert response.status_code == 422
    assert len(logged_batches) == 0


def test_predict_batch_endpoint(api_client: tuple[TestClient, list[list[dict[str, Any]]]]) -> None:
    client, logged_batches = api_client
    records = [
        _sample_payload(month=7, income=0.2),
        _sample_payload(month=7, income=0.5),
        _sample_payload(month=7, income=0.9),
    ]
    response = client.post("/predict/batch", json={"records": records})

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 3
    assert len(body["predictions"]) == 3
    for pred in body["predictions"]:
        assert 0.0 <= pred["fraud_probability"] <= 1.0
        assert pred["is_fraud_pred"] in (0, 1)

    assert len(logged_batches) == 1
    assert len(logged_batches[0]) == 3
