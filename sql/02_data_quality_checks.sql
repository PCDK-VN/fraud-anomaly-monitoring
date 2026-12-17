-- 02_data_quality_checks.sql
-- Leakage-free SQL data quality audit queries on raw_applications.

-- 1. Overall row count, distinct months, and fraud rate summary
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT month) AS distinct_months,
    SUM(CASE WHEN fraud_bool = 1 THEN 1 ELSE 0 END) AS total_fraud_rows,
    ROUND(100.0 * AVG(fraud_bool::DOUBLE PRECISION)::NUMERIC, 4) AS overall_fraud_rate_pct,
    SUM(CASE WHEN fraud_bool NOT IN (0, 1) OR fraud_bool IS NULL THEN 1 ELSE 0 END) AS invalid_target_rows
FROM raw_applications;

-- 2. Row count and fraud rate (%) per month (0-7)
SELECT
    month,
    COUNT(*) AS row_count,
    SUM(CASE WHEN fraud_bool = 1 THEN 1 ELSE 0 END) AS fraud_count,
    ROUND(100.0 * AVG(fraud_bool::DOUBLE PRECISION)::NUMERIC, 4) AS fraud_rate_pct
FROM raw_applications
GROUP BY month
ORDER BY month;

-- 3. Sentinel -1 counts and percentages across key numeric columns
SELECT
    column_name,
    sentinel_minus_one_count,
    ROUND(100.0 * sentinel_minus_one_count::NUMERIC / NULLIF(total_rows, 0), 2) AS sentinel_minus_one_pct
FROM (
    SELECT
        COUNT(*) AS total_rows,
        COUNT(*) FILTER (WHERE prev_address_months_count = -1) AS prev_address_months_count,
        COUNT(*) FILTER (WHERE current_address_months_count = -1) AS current_address_months_count,
        COUNT(*) FILTER (WHERE bank_months_count = -1) AS bank_months_count,
        COUNT(*) FILTER (WHERE session_length_in_minutes = -1) AS session_length_in_minutes,
        COUNT(*) FILTER (WHERE device_distinct_emails_8w = -1) AS device_distinct_emails_8w
    FROM raw_applications
) AS counts
CROSS JOIN LATERAL (
    VALUES
        ('prev_address_months_count', counts.prev_address_months_count),
        ('current_address_months_count', counts.current_address_months_count),
        ('bank_months_count', counts.bank_months_count),
        ('session_length_in_minutes', counts.session_length_in_minutes),
        ('device_distinct_emails_8w', counts.device_distinct_emails_8w)
) AS audit(column_name, sentinel_minus_one_count)
ORDER BY sentinel_minus_one_pct DESC;

-- 4. Zero-variance / single-value columns check (specifically verifying device_fraud_count)
SELECT
    'device_fraud_count' AS column_name,
    COUNT(DISTINCT device_fraud_count) AS distinct_values,
    MIN(device_fraud_count) AS min_value,
    MAX(device_fraud_count) AS max_value,
    CASE WHEN COUNT(DISTINCT device_fraud_count) <= 1 THEN TRUE ELSE FALSE END AS is_zero_variance
FROM raw_applications;
