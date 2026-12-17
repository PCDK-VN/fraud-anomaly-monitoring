from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from src.features.preprocessor import FEATURE_COLUMNS, build_preprocessor
from src.serving.model_loader import SENTINEL_MINUS_ONE_COLUMNS, prepare_inference_dataframe
from src.serving.schemas import FraudApplicationRequest


def _base_raw_record() -> dict[str, object]:
    example = FraudApplicationRequest.model_config["json_schema_extra"]["example"]
    assert isinstance(example, dict)
    return dict(example)


def test_prepare_inference_dataframe_parity_sentinels_and_zero_division() -> None:
    rec = _base_raw_record()
    for col in SENTINEL_MINUS_ONE_COLUMNS:
        rec[col] = -1

    # Force zero denominators to verify safe division -> NaN (never inf)
    rec["velocity_24h"] = 0.0
    rec["velocity_4w"] = 0.0
    rec["income"] = 0.0
    rec["email_is_free"] = 1
    rec["foreign_request"] = 1

    df = prepare_inference_dataframe([rec], FEATURE_COLUMNS)

    # Exact column ordering and parity with training FEATURE_COLUMNS
    assert list(df.columns) == FEATURE_COLUMNS
    assert df.shape == (1, len(FEATURE_COLUMNS))

    # All sentinel -1 columns must be converted to NaN
    for col in SENTINEL_MINUS_ONE_COLUMNS:
        assert np.isnan(df[col].iloc[0]), f"Expected NaN for sentinel -1 in {col}"

    # Zero denominators must yield NaN, not inf
    for ratio_col in ("velocity_ratio_6h_24h", "velocity_ratio_24h_4w", "credit_to_income_ratio"):
        val = df[ratio_col].iloc[0]
        assert np.isnan(val), f"Expected NaN for zero denominator in {ratio_col}, got {val}"
        assert not np.isinf(val)

    # Interaction flag must match SQL view CASE WHEN logic
    assert int(df["is_free_email_foreign"].iloc[0]) == 1


def test_end_to_end_lightgbm_pipeline_deterministic_and_bounded() -> None:
    rng = np.random.default_rng(42)
    records: list[dict[str, object]] = []
    labels: list[int] = []

    for i in range(120):
        rec = _base_raw_record()
        is_fraud = int(i % 10 == 0)
        rec["income"] = float(rng.uniform(0.1, 0.9))
        rec["credit_risk_score"] = int(rng.integers(50, 300) + (80 if is_fraud else 0))
        rec["velocity_6h"] = float(rng.uniform(500.0, 12000.0))
        rec["velocity_24h"] = float(rng.uniform(500.0, 10000.0))
        rec["velocity_4w"] = float(rng.uniform(1000.0, 9000.0))
        rec["prev_address_months_count"] = -1 if i % 4 == 0 else int(rng.integers(1, 120))
        rec["device_os"] = str(rng.choice(["linux", "windows", "macintosh", "other"]))
        records.append(rec)
        labels.append(is_fraud)

    x_df = prepare_inference_dataframe(records, FEATURE_COLUMNS)
    y_arr = np.asarray(labels, dtype=int)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LGBMClassifier(
                    n_estimators=10,
                    random_state=42,
                    verbose=-1,
                ),
            ),
        ]
    )
    pipeline.fit(x_df, y_arr)

    # Verify missing indicator columns were activated for sentinel -1 missingness
    num_imputer = pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"]
    assert len(num_imputer.indicator_.features_) >= 1

    probs_first = pipeline.predict_proba(x_df)
    probs_second = pipeline.predict_proba(x_df)

    assert probs_first.shape == (len(records), 2)
    assert np.all((probs_first >= 0.0) & (probs_first <= 1.0))
    assert np.allclose(probs_first, probs_second)
