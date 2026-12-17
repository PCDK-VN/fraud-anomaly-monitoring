# Fraud Anomaly Monitoring

[![CI](https://github.com/PCDK-VN/fraud-anomaly-monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/PCDK-VN/fraud-anomaly-monitoring/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Champion-2E7D32)
![MLflow](https://img.shields.io/badge/MLflow-3.x-0194E2?logo=mlflow&logoColor=white)
![Evidently AI](https://img.shields.io/badge/Evidently_AI-Drift_Monitoring-FF6F00)

An end-to-end production MLOps system for **Bank Account Fraud & Anomaly Detection** built on the NeurIPS Bank Account Fraud dataset (`Base.csv`), enforcing leakage-free temporal validation (`Months 0–7`) and `FPR <= 1%` threshold calibration. A unified `sklearn.pipeline.Pipeline` powers low-latency FastAPI serving with PostgreSQL prediction logging and automated Evidently AI Data & Prediction Drift alerting.

---

## Demo Walkthrough (30s)

https://github.com/user-attachments/assets/365ff705-66eb-4769-92ee-d1f5d1d555ee



- **FastAPI Swagger `/predict` & `/predict/batch`**: Real-time fraud scoring (`< 1 ms/record`, `~160–478 ms` per 500-record batch) with Pydantic v2 validation and automatic PostgreSQL `prediction_logs` persistence.
- **MLflow Experiment Comparison**: Side-by-side tracking of `isolation_forest_baseline` vs. `lightgbm_champion` parameters, `PR-AUC`, `Recall@1%FPR`, `threshold.json`, and serialized `Pipeline` artifacts.
- **Evidently AI Drift Report**: Interactive HTML & JSON audit detecting covariate shift (`13/34` features = `38.24% > 30%`) and prediction score drift across `Month 6` vs. `Month 7`.

---

## Architecture

```mermaid
flowchart LR
    subgraph OFFLINE["Offline Training & Quality Pipeline"]
        direction LR
        CSV["Base.csv"] --> RAW[("PostgreSQL<br/>raw_applications")]
        RAW --> SQL["SQL Quality Gate &<br/>vw_fraud_features"]
        SQL --> SPLIT["Temporal Split<br/>(Months 0–6)"]
        SPLIT --> PIPE["sklearn Pipeline<br/>(Imputer + Scaler + OneHot + LightGBM)"]
        PIPE --> MLF["MLflow Registry &<br/>Champion Artifacts"]
    end

    subgraph ONLINE["Online Serving & Monitoring Loop"]
        direction LR
        TRAFFIC["Month 7 Production<br/>Traffic Simulator"] --> API["FastAPI<br/>/predict & /predict/batch"]
        API --> LOGS[("PostgreSQL<br/>prediction_logs")]
        LOGS --> EVID["Evidently AI<br/>Data & Prediction Drift Report"]
    end

    MLF -.->|"Champion Pipeline +<br/>Calibrated Threshold"| API
    SQL -.->|"Month 6 Reference<br/>Features"| EVID
```

---

## Benchmark & Drift Evaluation

### Table 1 — Offline Test Benchmark (`Month 6`: 27,042 records, 1.34% fraud rate)

Thresholds were calibrated strictly on validation `Month 5` (`max_fpr = 0.01`) and evaluated blindly on `Month 6`:

| Metric (`Month 6` Blind Test) | Isolation Forest (Unsupervised Baseline) | LightGBM Champion (Supervised + SQL Features + Missing Indicators) |
| :--- | :---: | :---: |
| **PR-AUC** | `0.0179` | **`0.1575`** |
| **ROC-AUC** | `0.5590` | **`0.8571`** |
| **Precision** | `0.0342` | **`0.1970`** |
| **Recall** | `0.0304` | **`0.2541`** |
| **FPR** | `0.0117` | `0.0141` |
| **Recall@1%FPR** | `0.0221` | **`0.2238`** |
| **Recall@5%FPR** | `0.0829` | **`0.4696`** |

- **Serving Throughput**: Vectorized `/predict/batch` achieves `~160–478 ms` per 500-record batch (`< 1 ms/record`) end-to-end including PostgreSQL transaction logging.

### Table 2 — Production Drift & Delayed Ground-Truth Analysis (`Month 6` vs. `Month 7`: 24,211 records)

Comparing `Month 6` reference data (`27,042` rows) against live-logged `Month 7` traffic (`24,211` rows) across all 34 monitored columns (33 features + `fraud_probability`):

| Signal / Metric | `Month 6` (Reference) | `Month 7` (Production) | Drift / Operational Takeaway |
| :--- | :---: | :---: | :--- |
| **Evidently Drifted Columns** | — | **`13 / 34` (`38.24%`)** | Exceeds `30%` threshold — Dataset Drift **`TRIGGERED`** |
| **Prediction Drift (`fraud_probability`)** | — | **Wasserstein `0.1451`** | **`YES`** (`> 0.10` threshold) |
| **Top Drifted Features** | — | `velocity_4w`, `velocity_24h`, `zip_count_4w` | Strong temporal velocity & zip-volume shift |
| **Precision** | `19.70%` | **`27.37%`** | Higher precision as fewer borderline alerts fire |
| **Recall** | `25.41%` | `21.85%` | `-3.56 pp` recall drop under fixed `Month 5` threshold |
| **FPR** | `1.41%` | **`0.87%`** | Drops below 1% cap as score distribution shifts lower |
| **Predicted Alert Rate** | `1.73%` | `1.18%` | Alert volume shrinks `-31.8%` — signals threshold recalibration need |

### Visual Reports

#### MLflow Experiment Comparison
![MLflow Experiment Comparison](reports/drift/mlflow_comparison.png)

#### Evidently Data Drift Report
![Evidently Data Drift Report](reports/drift/evidently_drift.png)

---

## Testing & CI

All code quality and correctness gates run automatically on every push and pull request to `main` via [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (`ruff check src tests` + `pytest -v`), completely offline without requiring live PostgreSQL or trained model binaries:

| Test Suite | What It Verifies |
| :--- | :--- |
| [`tests/test_no_leakage.py`](tests/test_no_leakage.py) | Enforces pairwise disjoint, strictly chronological `train`/`val`/`test`/`prod` months in `configs/config.yaml`, and proves `SimpleImputer` & `StandardScaler` statistics are scoped strictly to `train` data. |
| [`tests/test_pipeline.py`](tests/test_pipeline.py) | Verifies `prepare_inference_dataframe()` parity with `vw_fraud_features` (`-1 -> NaN` sentinels, zero-denominator safe division -> `NaN`, exact column ordering) and deterministic `[0, 1]` `LGBMClassifier` pipeline outputs with missing indicators active. |
| [`tests/test_api.py`](tests/test_api.py) | Exercises `GET /health`, `POST /predict` (`200` & `422`), and `POST /predict/batch` via `TestClient` with an injected dummy `ChampionModelBundle` and monkeypatched DB logger. |

---

## Quickstart

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
```

### 2. Start PostgreSQL, MLflow & FastAPI Stack
```bash
docker compose up -d --build
```
- **MLflow UI**: http://localhost:5000
- **FastAPI Swagger UI**: http://localhost:8002/docs

### 3. Ingest Data & Run SQL Quality Gate
```bash
# Bulk-load stratified sample into PostgreSQL (add --full for all 1M rows)
python -m src.data.ingest

# Run fail-fast SQL quality checks & create vw_fraud_features
python -m src.data.quality
```

### 4. Train, Calibrate & Log to MLflow
```bash
python -m src.training.train
```

### 5. Simulate `Month 7` Production Traffic & Generate Drift Report
```bash
python -m src.monitoring.simulate_traffic --api-url http://localhost:8002 --batch-size 500 --reset-logs
python -m src.monitoring.drift_report
```

### 6. Run Linter & Automated Tests
```bash
ruff check src tests
pytest -v
```
