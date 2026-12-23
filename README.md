# 🏨 Hotel Booking Cancellation – End-to-End MLOps Pipeline

An end-to-end, reproducible MLOps system that predicts whether a hotel booking will be **cancelled**, built on `hotel_bookings.csv` (119,390 bookings, City + Resort hotel).  **DVC pipeline → Optuna multi-model search → MLflow tracking → rule-based champion selection → test-set quarantine → Streamlit serving → Docker → GitHub Actions CI/CD → drift monitoring → scheduled retraining**.

---

## Results (from the committed run)

| | |
|---|---|
| Champion | **Hist Gradient Boosting** |
| Validation accuracy (5-fold CV, full train split) | 83.97 % |
| Train/validation gap | 1.72 pp (limit: < 5 pp) |
| **Test accuracy** | **84.29 %** |
| **Test ROC-AUC** | **0.910** |
| Test precision / recall / F1 (cancelled class) | 0.742 / 0.658 / 0.698 |
| Model size / single-row latency | 0.24 MB / ~8 ms |

| Model | Size MB | Val acc % | Gap pp | Outcome |
|---|---|---|---|---|
| Hist Gradient Boosting | 0.24 | 83.97 | 1.72 | **champion** |
| Random Forest | 13.99 | 83.53 | 2.26 | finalist (costlier: 14 MB, 17 ms) |
| Decision Tree | 0.04 | 82.32 | 1.35 | below the 1 pp accuracy tolerance |
| KNN | 3.15 | 80.52 | 1.60 | below tolerance |
| Logistic Regression | 0.006 | 79.54 | 0.05 | below tolerance |
| Gaussian NB | 0.007 | 63.32 | 0.08 | below tolerance |

Numbers come from `reports/model_comparison.md` and `reports/metrics.json`; they will change slightly if you change `params.yaml` or the data.

---

## 🏛️ Architecture

```mermaid
flowchart TD
    subgraph Data["1. DVC data & feature pipeline"]
        Raw["data/raw/hotel_bookings.csv"] --> Ingest["src/data_ingestion.py<br/>validate, dedup, drop leakage"]
        Ingest --> Preprocess["src/data_preprocessing.py<br/>row cleaning + stratified split"]
        Preprocess --> Features["src/feature_engineering.py<br/>uses src/features.py"]
        Features --> XY["X/y train + test (test quarantined)"]
    end
    subgraph Train["2. Training & champion selection"]
        XY --> HPT["src/model_building.py<br/>Optuna x 6 models, 5-fold CV"]
        HPT --> MLflow["MLflow runs"]
        HPT --> Select["Gap < 5pp -> accuracy tolerance 1pp -> size/time/latency cost"]
        Select --> Champion["models/model.pkl"]
    end
    subgraph Eval["3. Evaluation"]
        Champion --> E["src/model_evaluation.py"] --> Metrics["reports/metrics.json"]
    end
    subgraph CI["4. GitHub Actions"]
        T["pytest"] --> R["dvc repro"] --> G["Quality gate: acc, AUC, gap"] --> D["Docker build + smoke test + push"]
    end
    subgraph Serve["5. Serving & monitoring"]
        Champion --> App["app.py (Streamlit)"] --> Logs["data/monitoring/inference_logs.csv"]
        Logs --> Drift["src/monitor_drift.py<br/>KS + chi-square"]
    end
    Drift --> CT[".github/workflows/scheduled_drift_retrain.yaml<br/>issue + webhook + dvc repro"]
    CT -.-> Champion
```

---

## 📁 Structure

```text
├── .dvc/ , .dvcignore
├── .github/workflows/
│   ├── main.yaml                       # CI/CD: test, dvc repro, quality gate, Docker
│   └── scheduled_drift_retrain.yaml    # weekly drift check, alert, continuous training
├── data/raw/hotel_bookings.csv         # source data (committed)
├── data/processed/train.csv, test.csv  # committed splits (drift reference + tests)
├── experiments/leakage_check.py        # evidence behind the dropped columns
├── models/model.pkl                    # active champion (other candidates are git-ignored)
├── reports/                            # metrics, comparison, selection, drift reports
├── src/
│   ├── features.py                     # shared feature engineering (train == serve)
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py
│   ├── model_evaluation.py
│   └── monitor_drift.py
├── tests/                              # 19 pytest tests
├── app.py                              # Streamlit app
├── Dockerfile, .dockerignore, .gitignore
├── dvc.yaml, dvc.lock, params.yaml
└── requirements.txt (serving), requirements-dvc.txt (training/CI)
```

---

## 🧭 Data decisions (important)

| Decision | Why |
|---|---|
| Drop `reservation_status`, `reservation_status_date` | They restate the target (`Canceled`/`No-Show` ⇔ `is_canceled=1`, verified in `tests/test_data.py`). Keeping them gives a fake ~100 % model. |
| Drop `assigned_room_type` | Assigned at/after check-in, unknown when the booking is made. |
| Drop arrival year / week / day | A year can't generalise to future dates; week and day are redundant with month (kept as month + sin/cos). |
| Remove 31,994 exact duplicate rows | Measured on all original columns, before any split, so copies can't leak across train/test. 87,396 rows remain. |
| Remove zero-guest rows and `adr` outside [0, 1000] | Impossible/extreme records (168 rows). |
| `company` → `has_company` flag; `agent` → categorical ID | `company` is ~94 % missing; `agent` has 333 values (rare ones pooled by the one-hot encoder). |
| Rare categories pooled at 1 % frequency | Keeps country/agent encodings compact; unseen categories are tolerated at serving time. |

**Known caveat:** `booking_changes` is recorded over the life of a booking, so part of its signal may only be known late. It is kept because it is a standard field in this dataset; remove it via `src/features.py` if you need a strict "at booking time" model.

### Differences from the Iris reference project

| Reference (Iris) | This project | Reason |
|---|---|---|
| 4 numeric features, `Scaler` + `Model` pipeline | 31 engineered features, `Preprocessor` (scale + one-hot) + `Model` pipeline | mixed numeric/categorical data |
| SVM, Gradient Boosting | Logistic Regression, **Hist** Gradient Boosting | SVC with probabilities and classic GB are impractically slow on ~70k rows |
| Search CV on all rows | Search CV on a stratified 15k sample; best config re-validated with CV on the **full** training split | keeps 6 × 20 trials tractable |
| Multiclass accuracy / macro metrics | Same + ROC-AUC and precision/recall/F1 for the cancelled class | imbalanced binary target (27.5 % cancelled) |
| KS drift test only | KS (numeric) + chi-square (categorical) | categorical inputs |
| `python src/x.py` | `python -m src.x` | stages import the shared `src.features` module |
| Python 3.11 | Python 3.13 | the version this project was built and tested on |

---

## 🚀 Quickstart

```bash
python -m venv myenv
# Windows: myenv\Scripts\activate      Linux/macOS: source myenv/bin/activate
pip install -r requirements-dvc.txt

dvc repro            # ingestion -> split -> features -> train 6 models -> evaluate
dvc metrics show
python -m pytest tests -v
```

`dvc repro` takes roughly 10 minutes on a 2-core machine (almost all of it model search). Lower `n_trials` or `tuning_sample_size` in `params.yaml` for faster experiments.

Inspect MLflow runs:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Drift monitoring
```bash
python -m src.monitor_drift --generate-sample-data   # normal traffic -> healthy
python -m src.monitor_drift --simulate-drift         # shifted traffic -> alert
```
Open `reports/drift_report.html`, or read `reports/drift_alert.md`. In the committed run, normal traffic showed 0/12 drifted features and the simulated shift 8/12.

### Streamlit app
```bash
streamlit run app.py
```
Tabs: **Cancellation Risk** (booking form → probability, logged for monitoring), **Model Lineage & Metrics**, **Data Drift & Monitoring**.

Live Demo : https://hotel-mlops-mz7rczfgejkkwxcnbg2o4j.streamlit.app/
### Docker
```bash
docker run -p 8501:8501 meghanaparuchuri23/hotel-cancellation-app:latest

Live demo : https://hub.docker.com/repository/docker/meghanaparuchuri23/hotel-cancellation-app/tags/latest/sha256-584c7ebfe9b71bcabd1bc1936f20c9369910843a21454b462d79baa82626ec9a
```

---

## ⚙️ CI/CD

* **`main.yaml`** (push / PR): `pytest` → `dvc repro` → quality gate (test accuracy ≥ 0.80, ROC-AUC ≥ 0.88, gap < 5 pp, no fallback selection) → Docker build + health-check smoke test → optional Docker Hub push (set `DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN` secrets).
* **`scheduled_drift_retrain.yaml`** (Mondays 00:00 UTC / manual): drift check → GitHub issue (+ optional `ALERT_WEBHOOK_URL`) → on drift, `pytest` + `dvc repro` + gate → commits `dvc.lock`, reports, `models/model.pkl` and the splits.

The gate thresholds sit below the current results (0.843 / 0.910) to leave room for run-to-run variation; tune them in the workflow `env` blocks.

## 📜 License
MIT
