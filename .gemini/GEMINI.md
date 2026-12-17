# Fraud Anomaly Monitoring — Always-On Workspace Rules

These engineering guardrails are non-negotiable for all code, SQL, notebooks, and configuration in `fraud-anomaly-monitoring`.

## 1. Zero Data Leakage Policy
- **Never** use random `train_test_split` or random K-Fold cross-validation across time.
- Always enforce strict temporal splitting by the `month` column as configured in `configs/config.yaml`:
  - `train_months`: `[0, 1, 2, 3, 4]`
  - `val_months`: `[5]`
  - `test_months`: `[6]`
  - `prod_months`: `[7]`
- Preprocessing transformers (`SimpleImputer`, `OneHotEncoder`, `StandardScaler`, feature encoders) must **ONLY** be fitted on `train_months` (`0–4`). Never fit, compute statistics, or tune thresholds on `test_months` (`6`) or `prod_months` (`7`).

## 2. Training-Serving Parity
- Bundle all feature transformations and the final estimator inside a single `sklearn.pipeline.Pipeline` artifact.
- FastAPI serving must load and execute this exact `Pipeline` artifact so inference uses identical preprocessing and feature ordering as training. Do not duplicate transformation logic in serving code.

## 3. Configuration & Secrets Hygiene
- Never hardcode business thresholds (e.g., `max_fpr`, `drift_share_threshold`), file paths, or database credentials in Python source files.
- Read business/pipeline parameters from `configs/config.yaml` and secrets/connection settings from environment variables (`.env` via `pydantic-settings` or `os.environ`).

## 4. Domain Metrics First
- Fraud detection is heavily class-imbalanced: **never** optimize or evaluate models using raw `accuracy`.
- Always compute and report:
  - `PR-AUC` (Average Precision)
  - `Precision`, `Recall`, `FPR` (at the calibrated decision threshold)
  - `Recall@1%FPR` (threshold calibrated strictly on validation `month 5` to satisfy `max_fpr: 0.01`, then evaluated on `test_months` `6`).

## 5. Code Quality & Verification
- Write clean, modular, type-hinted Python 3.12 code.
- After creating or modifying Python modules, verify formatting and linting with `ruff check .` (and `ruff format --check .` if applicable), and run `pytest` when tests exist.

## 6. Mentorship Communication
- After completing code tasks, briefly explain the **"why"** behind key ML and MLOps design choices in **Vietnamese** (e.g., why temporal splits prevent future leakage, why `Recall@1%FPR` matters for fraud operations, why `Pipeline` guarantees parity).
