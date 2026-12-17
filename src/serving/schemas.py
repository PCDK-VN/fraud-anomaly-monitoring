from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class FraudApplicationRequest(BaseModel):
    """Raw application payload matching Base.csv (excluding fraud_bool and device_fraud_count)."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "income": 0.6,
                "name_email_similarity": 0.72,
                "prev_address_months_count": -1,
                "current_address_months_count": 36,
                "customer_age": 30,
                "days_since_request": 0.012,
                "intended_balcon_amount": 15.5,
                "payment_type": "AB",
                "zip_count_4w": 1200,
                "velocity_6h": 5200.0,
                "velocity_24h": 4800.0,
                "velocity_4w": 5100.0,
                "bank_branch_count_8w": 8,
                "date_of_birth_distinct_emails_4w": 6,
                "employment_status": "CA",
                "credit_risk_score": 145,
                "email_is_free": 1,
                "housing_status": "BC",
                "phone_home_valid": 0,
                "phone_mobile_valid": 1,
                "bank_months_count": 12,
                "has_other_cards": 0,
                "proposed_credit_limit": 500.0,
                "foreign_request": 0,
                "source": "INTERNET",
                "session_length_in_minutes": 8.5,
                "device_os": "linux",
                "keep_alive_session": 1,
                "device_distinct_emails_8w": 1,
                "month": 7,
            }
        }
    )

    income: float
    name_email_similarity: float
    prev_address_months_count: int
    current_address_months_count: int
    customer_age: int
    days_since_request: float
    intended_balcon_amount: float
    payment_type: str
    zip_count_4w: int
    velocity_6h: float
    velocity_24h: float
    velocity_4w: float
    bank_branch_count_8w: int
    date_of_birth_distinct_emails_4w: int
    employment_status: str
    credit_risk_score: int
    email_is_free: int
    housing_status: str
    phone_home_valid: int
    phone_mobile_valid: int
    bank_months_count: int
    has_other_cards: int
    proposed_credit_limit: float
    foreign_request: int
    source: str
    session_length_in_minutes: float
    device_os: str
    keep_alive_session: int
    device_distinct_emails_8w: int
    month: int | None = None


class BatchPredictionRequest(BaseModel):
    records: list[FraudApplicationRequest] = Field(min_length=1)


class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud_pred: int
    threshold_used: float
    model_name: str
    mlflow_run_id: str


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    mlflow_run_id: str
    threshold: float
