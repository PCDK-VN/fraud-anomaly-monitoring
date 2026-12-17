-- 01_create_tables.sql
-- Core schema for Bank Account Fraud ingestion and prediction logging.

CREATE TABLE IF NOT EXISTS raw_applications (
    application_id BIGSERIAL PRIMARY KEY,
    fraud_bool SMALLINT NOT NULL,
    income DOUBLE PRECISION,
    name_email_similarity DOUBLE PRECISION,
    prev_address_months_count INTEGER,
    current_address_months_count INTEGER,
    customer_age INTEGER,
    days_since_request DOUBLE PRECISION,
    intended_balcon_amount DOUBLE PRECISION,
    payment_type VARCHAR(16),
    zip_count_4w INTEGER,
    velocity_6h DOUBLE PRECISION,
    velocity_24h DOUBLE PRECISION,
    velocity_4w DOUBLE PRECISION,
    bank_branch_count_8w INTEGER,
    date_of_birth_distinct_emails_4w INTEGER,
    employment_status VARCHAR(16),
    credit_risk_score INTEGER,
    email_is_free SMALLINT,
    housing_status VARCHAR(16),
    phone_home_valid SMALLINT,
    phone_mobile_valid SMALLINT,
    bank_months_count INTEGER,
    has_other_cards SMALLINT,
    proposed_credit_limit DOUBLE PRECISION,
    foreign_request SMALLINT,
    source VARCHAR(32),
    session_length_in_minutes DOUBLE PRECISION,
    device_os VARCHAR(32),
    keep_alive_session SMALLINT,
    device_distinct_emails_8w INTEGER,
    device_fraud_count INTEGER,
    month SMALLINT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_raw_applications_month
    ON raw_applications (month);

CREATE TABLE IF NOT EXISTS prediction_logs (
    log_id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    model_version VARCHAR(64),
    month INT,
    payload JSONB,
    fraud_probability DOUBLE PRECISION,
    is_fraud_pred INT,
    threshold_used DOUBLE PRECISION
);

CREATE INDEX IF NOT EXISTS idx_prediction_logs_created_at
    ON prediction_logs (created_at);
