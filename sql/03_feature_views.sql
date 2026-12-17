-- 03_feature_views.sql
-- Leakage-free feature view converting sentinel -1 values to NULL,
-- dropping zero-variance device_fraud_count, and adding row-level engineered ratios.

CREATE OR REPLACE VIEW vw_fraud_features AS
SELECT
    application_id,
    fraud_bool,
    income,
    name_email_similarity,
    NULLIF(prev_address_months_count, -1) AS prev_address_months_count,
    NULLIF(current_address_months_count, -1) AS current_address_months_count,
    customer_age,
    days_since_request,
    intended_balcon_amount,
    payment_type,
    zip_count_4w,
    velocity_6h,
    velocity_24h,
    velocity_4w,
    bank_branch_count_8w,
    date_of_birth_distinct_emails_4w,
    employment_status,
    credit_risk_score,
    email_is_free,
    housing_status,
    phone_home_valid,
    phone_mobile_valid,
    NULLIF(bank_months_count, -1) AS bank_months_count,
    has_other_cards,
    proposed_credit_limit,
    foreign_request,
    source,
    NULLIF(session_length_in_minutes, -1) AS session_length_in_minutes,
    device_os,
    keep_alive_session,
    NULLIF(device_distinct_emails_8w, -1) AS device_distinct_emails_8w,
    month,
    -- Leakage-free row-level engineered features
    velocity_6h / NULLIF(velocity_24h, 0.0) AS velocity_ratio_6h_24h,
    velocity_24h / NULLIF(velocity_4w, 0.0) AS velocity_ratio_24h_4w,
    proposed_credit_limit / NULLIF(income, 0.0) AS credit_to_income_ratio,
    CASE
        WHEN email_is_free = 1 AND foreign_request = 1 THEN 1
        ELSE 0
    END AS is_free_email_foreign
FROM raw_applications;
