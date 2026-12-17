---
name: fraud-mlops
description: End-to-end production ML engineering workflow for tabular fraud/anomaly detection using PostgreSQL, scikit-learn Pipeline, LightGBM, Isolation Forest, MLflow, FastAPI, and Evidently AI.
---

# Fraud Anomaly Monitoring MLOps Workflow

Follow this end-to-end workflow when implementing or extending components of `fraud-anomaly-monitoring`.

## 1. Data & SQL Layer
- **Sentinel Missing Values**: In the Bank Account Fraud dataset (`data/raw/Base.csv`), numeric columns use `-1` (and occasionally negative sentinel values) to represent missing data. Convert `-1` sentinels to `np.nan` inside the preprocessing pipeline or explicit cleaning step before imputation (`SimpleImputer`), and keep categorical missing values explicitly handled (`OneHotEncoder(handle_unknown="ignore")`).
- **Temporal & Reproducible Sampling**: Read `raw_path`, `sample_frac`, `random_state`, and `split` months from `configs/config.yaml`. Enforce temporal splits (`0–4` train, `5` val, `6` test, `7` prod) with zero leakage.
- **PostgreSQL Audit & Views**: Write SQL scripts in `sql/` for:
  - Table schemas (e.g., raw/staged transactions, `prediction_logs`).
  - Leakage-free data quality audits (row counts, fraud rate, missing/`-1` rates, and feature summaries grouped by `month`).

## 2. Modeling & MLflow
- **Unsupervised Baseline (`IsolationForest`)**: Fit `IsolationForest` strictly on **non-fraud** (`fraud_bool == 0`) rows from `train_months` (`0–4`) inside a `sklearn.pipeline.Pipeline`. Map anomaly scores consistently so higher scores indicate higher fraud likelihood.
- **Supervised Model (`LGBMClassifier`)**: Train `LGBMClassifier` on `train_months` (`0–4`) inside a `sklearn.pipeline.Pipeline` with `ColumnTransformer` preprocessing (`SimpleImputer`, `OneHotEncoder`, `StandardScaler` as needed).
- **Threshold Calibration**: On validation `month 5` only, sweep predicted probabilities/scores to find the decision threshold that maximizes `Recall` subject to `FPR <= max_fpr` (read `max_fpr` from `configs/config.yaml`, default `0.01`). Evaluate final metrics (`PR-AUC`, `Precision`, `Recall`, `FPR`, `Recall@1%FPR`) on `test_months` (`6`).
- **MLflow Tracking**: Log to `mlflow_tracking_uri` under `experiment_name` from `configs/config.yaml`:
  - Parameters (model hyperparameters, `sample_frac`, `max_fpr`, split months).
  - Metrics (validation and test `PR-AUC`, `Precision`, `Recall`, `FPR`, `Recall@1%FPR`).
  - Artifacts: the fitted `sklearn.pipeline.Pipeline` model and a `threshold.json` artifact containing the calibrated threshold and metadata.

## 3. Serving & Monitoring
- **FastAPI Serving (`src/serving/`)**:
  - Load the fitted `Pipeline` and calibrated `threshold.json` (from MLflow or configured model URI/path).
  - Validate incoming request payloads with **Pydantic v2** schemas and load settings via `pydantic-settings` from `.env` and `configs/config.yaml`.
  - Return prediction probability, binary fraud flag (using the calibrated threshold), and model version/run metadata.
  - Log every prediction request and output to PostgreSQL `prediction_logs` via SQLAlchemy.
- **Drift Monitoring (`src/monitoring/`)**:
  - Compare reference data (`val_months` + `test_months`, i.e. `month 5–6`) against production data (`prod_months`, i.e. `month 7` or `prediction_logs`).
  - Generate **Evidently AI** Data Drift and Prediction Drift reports (both `.html` and `.json`) into `reports/drift/`.
  - Flag drift alerts when the drifted feature share exceeds `monitoring.drift_share_threshold` from `configs/config.yaml`.
