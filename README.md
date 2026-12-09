# EduPredict AI – Student Performance Prediction System

A full-stack MLOps mini project that predicts whether a student will **PASS** or is **AT RISK**. It uses a
React dashboard, a FastAPI backend and a reproducible machine-learning pipeline built on **Git, DVC, Feast and
MLflow**.

![Dashboard](docs/screenshots/dashboard.png)

---

## Contents
1. [Project abstract](#1-project-abstract)
2. [Problem statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [System architecture](#4-system-architecture)
5. [Technology stack](#5-technology-stack)
6. [MLOps workflow](#6-mlops-workflow)
7. [Database design](#7-database-design)
8. [Machine learning methodology](#8-machine-learning-methodology)
9. [Model evaluation](#9-model-evaluation)
10. [Installation instructions (Windows)](#10-installation-instructions-windows)
11. [Execution instructions (Windows)](#11-execution-instructions-windows)
12. [Screenshots](#12-screenshots)
13. [Future scope](#13-future-scope)
14. [Conclusion](#14-conclusion)
15. [MLOps practicals checklist](#15-mlops-practicals-checklist)

Also see: [API reference](#api-reference) · [Testing](#testing) · [Project structure](#project-structure) ·
[Git branching workflow](docs/GIT_WORKFLOW.md) · [Troubleshooting](#troubleshooting)

---

## 1. Project abstract

EduPredict AI is an early-warning system for academic performance. A teacher enters a student's academic
indicators: study hours, attendance, previous marks, assignment completion, sleep, extracurricular level and
family-income category. The system returns a **calibrated probability** that the student is at risk of failing,
a risk level, the features that drove the prediction, and suggested improvement actions.

The model is trained on the real, anonymised **UCI Student Performance** dataset (Cortez & Silva, 2008, CC BY 4.0).
A documented data-mapping layer converts it into the application's schema. Fields the dataset does not contain
are reported as unavailable; they are never invented. The training and serving lifecycle is automated as a seven-stage **DVC**
pipeline. Features are served through a **Feast** feature store. Every experiment and model version is tracked in
**MLflow**, and the API serves the registered *champion* model. A React dashboard visualises predictions, cohort
analytics, model evaluation, drift monitoring and live pipeline status. Every number it shows is computed from
real records.

## 2. Problem statement

Students who are going to fail a course are usually noticed too late, after the final exam. Teachers have
early indicators (attendance, earlier marks, study habits) but no consistent, data-driven way to combine them and
rank which students need support first. Ad-hoc ML notebooks don't solve this either: they aren't reproducible,
they don't version data or models, and they can't be safely put in front of teachers.

**Goal:** build a reproducible, end-to-end system that predicts *Pass* vs. *At Risk* early in the term, explains
each prediction, and manages the full ML lifecycle (data → features → training → registry → serving → monitoring)
with standard MLOps tools.

## 3. Objectives

1. Build a binary classifier (Pass / At Risk) from early-term indicators, **without target leakage**.
2. Compare Logistic Regression, Decision Tree, Random Forest and KNN with cross-validation, and select the best.
3. Return **calibrated probabilities**, per-prediction feature contributions and actionable suggestions.
4. Version code with **Git** and data/pipelines with **DVC**; make every result reproducible from `dvc repro`.
5. Serve features through a **Feast** feature store (offline for training, online for inference).
6. Track experiments, metrics, artifacts and model versions with **MLflow** (model registry + *champion* alias).
7. Expose everything through a validated **FastAPI** REST API with SQLite persistence.
8. Provide a modern, responsive **React** dashboard for predictions, analytics, datasets, experiments, monitoring and
   pipeline status, showing only real data and honest empty states.

## 4. System architecture

```
                         ┌──────────────────────────── React + Vite + Tailwind (frontend/) ───────────────────────────┐
                         │ Dashboard · Predict · Students · Analytics · Datasets · Experiments · Monitoring · Pipeline │
                         └──────────────────────────────────────────────┬──────────────────────────────────────────────┘
                                                                        │ REST/JSON (Axios, CORS)
┌───────────────────────────────────────────────────── FastAPI (backend/app) ──────────────────────────────────────────────────┐
│ /predict  /students  /analytics  /model/*  /experiments  /pipeline/*  /datasets/*  /monitoring  /features/{id}  /health      │
│   │ ModelService ──loads──► MLflow Registry  models:/edupredict-student-performance@champion  (fallback: models/model.joblib) │
│   │ SQLite (students, predictions, datasets)        Feast online store (SQLite)  ◄── online feature reads / writes           │
│   └ PipelineRunner ──► `dvc repro`                  reports/pipeline_status.json ◄── stage execution records                │
└──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                                        ▲ registers champion model, metrics, artifacts
┌────────────────────────────────────────────── DVC pipeline (dvc.yaml, params.yaml) ──────────────────────────────────────────┐
│ data/raw/uci.dvc ─► ingest ─► validate ─► preprocess ─► featurize ─► train ─► evaluate ─► register  ─► (API) deploy          │
│   (DVC-tracked)    mapping    schema/      cleaning,     Feast apply  4 models   test-set   MLflow model                      │
│                    layer      ranges       group split   + materialize CV + MLflow metrics  registry                          │
└──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

* **ml/**: the pipeline package (schema, mapping layer, validation, feature engineering, stages).
* **feature_repo/**: Feast repository (entity `student`, feature view `student_academic_features`).
* **backend/**: FastAPI service, SQLite persistence, model serving, analytics, monitoring, pipeline control.
* **frontend/**: React single-page app.

## 5. Technology stack

| Layer | Technology |
|---|---|
| Frontend | React 19, Vite 7, Tailwind CSS 4, Lucide React icons, Recharts 3, Axios, React Router 7 |
| Backend | Python 3.13, FastAPI, Pydantic v2, Uvicorn |
| Machine learning | scikit-learn 1.9, pandas, NumPy, joblib |
| Database | SQLite (application data, MLflow backend store, Feast online store) |
| Data & pipeline versioning | Git, DVC 3 (local remote) |
| Feature store | Feast 0.69 (file offline store, SQLite online store) |
| Experiment tracking & registry | MLflow 3 (SQLite backend, model registry with aliases) |
| Testing | pytest + FastAPI TestClient, Vitest + Testing Library |

## 6. MLOps workflow

| # | Stage (DVC) | Script | What it does | Outputs |
|---|---|---|---|---|
| 1 | `ingest` | `ml/stages/ingest.py` | Reads the configured source (`params.yaml → data.source`) and maps it to the canonical schema | `data/interim/ingested.csv`, `reports/ingest_report.json` |
| 2 | `validate` | `ml/stages/validate.py` | Row count, required columns, types, value ranges, categories, labels, class balance. **Fails the pipeline on errors** | `reports/validation_report.json` |
| 3 | `preprocess` | `ml/stages/preprocess.py` | Duplicate removal, impossible values → missing, IQR outlier inspection, reproducible **group-aware stratified split** | `data/processed/train.csv`, `test.csv`, `reports/preprocess_report.json` |
| 4 | `featurize` | `ml/stages/featurize.py` | Profiles engineered features; exports features to the **Feast** offline source; `feast apply`; materialises the online store | `data/features/*.parquet`, Feast registry + online store |
| 5 | `train` | `ml/stages/train.py` | Loads the training split **from Feast** (point-in-time join); grid-searched CV for 4 algorithms; selects by CV F1; calibrates; logs nested **MLflow** runs | `models/model.joblib`, `models/candidates/`, `models/metadata.json` |
| 6 | `evaluate` | `ml/stages/evaluate.py` | Held-out test metrics, confusion matrix, calibration curve, permutation importance; logs to MLflow | `reports/metrics.json`, `reports/evaluation_report.json` |
| 7 | `register` | `ml/stages/register.py` | Logs the calibrated pipeline to MLflow, registers a new **model version**, sets alias `champion` | `models/registry.json` |
| 8 | *deploy* | `backend/app/model_service.py` | The API loads `models:/edupredict-student-performance@champion` and records the deployment | live API |

Every stage writes a real execution record (status, start/end, duration, log file) to
`reports/pipeline_status.json`, and its log to `logs/pipeline/<stage>.log`. The **MLOps Pipeline** page reads
these records, so it never shows a run that didn't happen. You can run the pipeline from the UI (it launches
`dvc repro`) or from the command line.

Changing any dependency (code, data or a parameter) makes DVC re-run only the affected stages:

```text
params.yaml: training.cv_folds 5 → 10   ⇒  dvc repro re-runs train → evaluate → register
data/raw/uci changed (dvc add)          ⇒  dvc repro re-runs everything from ingest
```

## 7. Database design

SQLite file: `backend/edupredict.db` (created automatically).

```text
students                                   predictions                                 datasets
─────────────────────────────────          ──────────────────────────────────          ──────────────────────────
id                 INTEGER PK              id                  INTEGER PK              id           INTEGER PK
student_id         TEXT UNIQUE  ◄──────────student_id          TEXT (indexed)          filename     TEXT
name               TEXT                    student_name        TEXT                    stored_path  TEXT
study_hours_per_week       REAL            inputs              TEXT (JSON, 7 features) n_rows       INTEGER
attendance_pct             REAL            predicted_result    'Pass' | 'At Risk'      n_columns    INTEGER
previous_marks             REAL            probability_at_risk REAL                    profile      TEXT (mapping profile)
assignments_completed_pct  REAL            confidence          REAL                    has_target   INTEGER
sleep_hours_per_day        REAL            risk_level          TEXT                    validation   TEXT (JSON report)
extracurricular_level      TEXT            contributions       TEXT (JSON)             mapping      TEXT (JSON)
family_income_category     TEXT            recommendations     TEXT (JSON)             uploaded_at  TEXT
source                     TEXT            model_name, model_version  TEXT
created_at, updated_at     TEXT            latency_ms          REAL
                                           source              TEXT (form | batch:<id> | feature_store)
                                           created_at          TEXT (indexed)
```

* A student has many predictions. The *latest* prediction per student drives the dashboard KPIs, and earlier ones
  drive the improvement trends.
* MLflow uses its own SQLite store (`mlflow.db`); Feast uses `feature_repo/data/online_store.db`.

## 8. Machine learning methodology

### 8.1 Data and the mapping layer

| Canonical feature | UCI source column | Transformation |
|---|---|---|
| Study Hours Per Week | `studytime` (bands 1–4) | band midpoints: 1, 3.5, 7.5, 12 hours |
| Attendance Percentage | `absences` | `100 × (1 − absences / 180)` – **estimate**, 180 school days assumed (`params.yaml`) |
| Previous Marks | `G1` (first-period grade, 0–20) | × 5 → percentage |
| Extracurricular Activity Level | `activities` (yes/no) | yes → Moderate, no → No Activity |
| Assignments Completed % | — | **not available** in the dataset |
| Sleep Hours Per Day | — | **not available** |
| Family Income Category | — | **not available** |
| **Target** | `G3` (final grade) | `G3 ≥ 10` → Pass, otherwise At Risk |

* Unavailable features are left empty and **dropped from training**. The API reports them as *not used by the
  current model*, and the prediction form marks them so.
* `G2` and `G3` are **never** used as inputs (G3 defines the label; G2 is almost the final grade).
* A clearly labelled **SYNTHETIC** development dataset (`scripts/generate_synthetic_data.py`; IDs `SYN-…`, column
  `data_source = SYNTHETIC`) covers all 7 fields and is used for development and tests. Switch with
  `params.yaml → data.source: synthetic`. It is never presented as real data.
* Any uploaded CSV is mapped automatically (column aliases are recognised; UCI-format files are detected).

### 8.2 Preprocessing and leakage prevention
* Duplicate rows and duplicate IDs are removed. Impossible values (outside the schema range) become missing.
* Missing values are imputed (median for numeric, most-frequent for categorical) **inside the model pipeline, fitted on
  the training split only**.
* Categorical features are one-hot encoded. Numeric features are standardised for Logistic Regression and KNN only
  ("where appropriate").
* IQR outliers are **inspected and reported** but kept, because they are valid values.
* **Split:** 80/20, `random_state=42`, `StratifiedGroupKFold`. 382 students appear in both UCI files (Maths and
  Portuguese), so the split groups records by a student pseudo-identity and **no student appears in both train and
  test** (verified by a test).

### 8.3 Feature engineering (inside the pipeline, so serving = training)
* `effective_study_hours = study_hours × attendance / 100`
* `low_attendance_flag = attendance < 75 %`
* `engagement_index = mean(attendance, assignments)` (only when both inputs are available)

### 8.4 Model training and selection
* Algorithms: Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbours. Class weights are balanced
  where supported.
* A small hyper-parameter grid per algorithm, with 5-fold group-aware stratified CV **on the training split only**.
* Selection metric: **cross-validated F1 for the At Risk class**. The test set is never used for selection.
* The winning pipeline is wrapped in `CalibratedClassifierCV(method="sigmoid")` so the reported probability is
  calibrated.
* Saved: model, preprocessing pipeline (inside the model), feature list, metrics, metadata (data hashes, library
  versions, seed). All are logged to MLflow.

### 8.5 Explanations and recommendations
* **Contributing features:** for each feature, how much the At-Risk probability changes when that value is replaced
  by the typical (median or most common) training value.
* **Suggested actions:** rule-based guidance derived from the entered values. The UI labels it as guidance, not
  model output.

## 9. Model evaluation

Results of the current pipeline run on the UCI data (`reports/evaluation_report.json`). The test set has 209
held-out students (163 Pass / 46 At Risk); the positive class is **At Risk**.

| Model | CV F1 (train, 5-fold) | Test accuracy | Test precision | Test recall | Test F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.713 ± 0.064 | 0.847 | 0.609 | 0.848 | 0.709 | 0.923 |
| **Decision Tree** (selected, depth 3) | **0.760 ± 0.073** | 0.852 | 0.636 | 0.761 | 0.693 | 0.920 |
| Random Forest | 0.726 ± 0.053 | 0.837 | 0.597 | 0.804 | 0.685 | 0.914 |
| K-Nearest Neighbours | 0.686 ± 0.093 | 0.799 | 0.545 | 0.522 | 0.533 | 0.850 |

**Served model** (calibrated Decision Tree): accuracy **85.2 %** (majority-class baseline 78.0 %), precision 63.6 %,
recall 76.1 %, F1 69.3 %, ROC-AUC 0.920, Brier score 0.095.

Confusion matrix (rows = actual, columns = predicted):

|  | Predicted Pass | Predicted At Risk |
|---|---|---|
| **Actual Pass** | 143 | 20 |
| **Actual At Risk** | 11 | 35 |

**Observations (honest reading of the results)**
* The model catches 35 of the 46 at-risk students (76 %), at the cost of 20 false alarms. For an early-warning tool,
  that trade-off is usually acceptable.
* Logistic Regression scored slightly higher F1 *on the test set*. Selection was done on cross-validated
  training scores, as it should be; choosing by test score would leak test information into model selection.
* Permutation importance shows **Previous Marks** dominates (ROC-AUC drop 0.40). Study time, estimated attendance and
  extracurricular activity add almost nothing for this model on this data. The attendance estimate derived from
  the absence count is coarse.
* The numbers above come from one real dataset of two Portuguese schools. They do not guarantee performance on a
  different institution's data; retrain on local data (Dataset Management → *Use for training*).

## 10. Installation instructions (Windows)

Prerequisites: **Windows 10/11**, **Python 3.11–3.13**, **Node.js 20+**, **Git**.

```bat
git clone <your-repository-url> EduPredict-AI
cd EduPredict-AI
scripts\windows\setup.bat
```

`setup.bat` creates `.venv`, installs the Python and npm packages, copies the `.env.example` files, fetches the
datasets (`dvc pull`, or downloads UCI and generates the synthetic set) and runs the pipeline.

Manual equivalent (PowerShell or cmd, from the project root):

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend && npm install && cd ..
copy backend\.env.example backend\.env
copy frontend\.env.example frontend\.env
.venv\Scripts\python.exe scripts\download_uci_dataset.py
.venv\Scripts\python.exe scripts\generate_synthetic_data.py
```

> **Windows Smart App Control note.** On the development machine, Smart App Control blocked some unsigned native
> files. The project works around this without disabling any protection:
> * Commands use `python -m dvc / mlflow / feast` instead of the `.venv\Scripts\*.exe` launchers.
> * `mmh3` is pinned to 5.2.1.
> * If `import sqlalchemy` reports a blocked `_collections_cy` DLL, reinstall SQLAlchemy as pure Python:
>   `set DISABLE_SQLALCHEMY_CEXT=1 && .venv\Scripts\python.exe -m pip install --force-reinstall --no-deps --no-binary sqlalchemy sqlalchemy==2.1.10`
> * The frontend uses Vite 7 with Rollup's official WebAssembly build (`overrides` in `frontend/package.json`),
>   because the native Rollup/Rolldown binaries were blocked.

## 11. Execution instructions (Windows)

Open four terminals in the project root.

| What | Command | URL |
|---|---|---|
| 1. MLOps pipeline | `scripts\windows\run_pipeline.bat` (= `set PATH=%CD%\.venv\Scripts;%PATH%` then `python -m dvc repro`) | – |
| 2. Backend (FastAPI) | `scripts\windows\run_backend.bat` (= `.venv\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000 --reload`) | http://127.0.0.1:8000/docs |
| 3. Frontend (React) | `scripts\windows\run_frontend.bat` (= `cd frontend` then `npm run dev`) | http://127.0.0.1:5173 |
| 4. MLflow UI | `scripts\windows\run_mlflow.bat` (= `.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000`) | http://127.0.0.1:5000 |

Other useful commands (run with the venv first on PATH: `set PATH=%CD%\.venv\Scripts;%PATH%`):

```bat
python -m dvc status                 :: are outputs up to date with code / data / params?
python -m dvc dag                    :: show the pipeline graph
python -m dvc metrics show           :: metrics tracked by DVC
python -m dvc params diff            :: parameter changes vs. last commit
python -m dvc push                   :: upload data & model artifacts to the DVC remote
cd feature_repo && python -m feast.cli.cli feature-views list && cd ..
scripts\windows\run_tests.bat        :: pytest + vitest
```

**Retraining on another dataset:** open *Dataset Management* → upload a labelled CSV → *Use for training* →
*MLOps Pipeline* → *Run pipeline*. Or edit `params.yaml → data.source` and run `dvc repro`.

## 12. Screenshots

Captured from the running application. The predictions shown came from batch-predicting
`data/samples/sample_batch_SYNTHETIC.csv`, so the student names are synthetic placeholders.

| | |
|---|---|
| **Dashboard** ![](docs/screenshots/dashboard.png) | **Predict Performance** ![](docs/screenshots/predict.png) |
| **Analytics & model evaluation** ![](docs/screenshots/analytics.png) | **ML Experiments (MLflow)** ![](docs/screenshots/experiments.png) |
| **MLOps Pipeline** ![](docs/screenshots/pipeline.png) | **Dataset Management** ![](docs/screenshots/datasets.png) |
| **Model Monitoring** ![](docs/screenshots/monitoring.png) | **Students** ![](docs/screenshots/students.png) |

## 13. Future scope

* Collect the fields missing from the UCI data (assignments, sleep, income) from a partner institution so all 7
  inputs carry signal, and use real attendance logs instead of the absence-based estimate.
* Time-aware features (attendance trend, mark trajectories) with real event timestamps in Feast.
* SHAP explanations and fairness auditing (e.g. performance across income groups) before any real deployment.
* Authentication and role-based access (teacher / admin), audit logging, and encryption of student data.
* CI/CD with GitHub Actions (tests + `dvc repro` on pull requests, CML reports), Docker images, and a cloud DVC
  remote (S3 / Azure Blob / Google Drive).
* Automated retraining when the monitoring page detects significant drift (PSI > 0.25).

## 14. Conclusion

EduPredict AI shows a complete, reproducible ML lifecycle on real student data. A documented mapping layer adapts
the dataset honestly. DVC makes every result reproducible from code, data and parameters. Feast serves the same
features for training and inference. MLflow tracks every experiment and manages model versions. FastAPI and React
put the model in front of teachers with explanations and monitoring. The calibrated Decision Tree reaches 85.2 %
accuracy and catches 76 % of at-risk students on held-out data. The project is equally clear about its limits:
previous marks dominate, and three of the seven inputs are absent from the training data.

## 15. MLOps practicals checklist

| # | Practical | Status | Where to demonstrate |
|---|---|---|---|
| 1 | **Git & GitHub** – repository structure, `.gitignore`, version-controlled code, README, branching workflow | ✅ Implemented | `git log --oneline`, `git branch -a`; [.gitignore](.gitignore) (excludes data, models, `.env`, uploads, DBs); [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md). *Pushing to GitHub needs your own remote:* `git remote add origin <url>` then `git push -u origin main develop` |
| 2 | **DVC** – init, dataset tracking & versioning, pipeline config, reproducibility | ✅ Implemented | `.dvc/`, `data/raw/uci.dvc`, `data/synthetic/synthetic_dev_students.csv.dvc`, [dvc.yaml](dvc.yaml) (7 stages), `dvc.lock`, [params.yaml](params.yaml); run `python -m dvc dag`, `python -m dvc status`, `python -m dvc repro` |
| 3 | **Data processing pipeline** – ingestion, validation, cleaning, feature engineering, training, evaluation | ✅ Implemented | [ml/stages/](ml/stages) (one module per stage), [ml/mapping.py](ml/mapping.py), [ml/validation.py](ml/validation.py), [ml/features.py](ml/features.py); reports in `reports/`; logs in `logs/pipeline/` |
| 4 | **Feature store – Feast** – entity, feature view, offline & online retrieval | ✅ Implemented | [feature_repo/features.py](feature_repo/features.py); `feast feature-views list`; offline retrieval in `ml/data_access.py` (training reads via point-in-time join); online retrieval `GET /features/{student_id}`, `POST /predict/student/{id}` and the ⚡ button on the **Students** page |
| 5 | **MLflow** – experiments, params, metrics, artifacts, registry & versions | ✅ Implemented | MLflow UI (http://127.0.0.1:5000) → experiment `edupredict-student-performance` (nested run per algorithm); *Models* → `edupredict-student-performance` with alias `champion`; **ML Experiments** page in the app |
| 6 | **MLOps pipeline dashboard** – stage status, execution time, last run, success/failure, logs | ✅ Implemented | **MLOps Pipeline** page: 8 stages from real execution records, *View logs*, *Run pipeline* (`dvc repro`), *Check DVC status* |

---

## API reference

Interactive docs at **http://127.0.0.1:8000/docs**.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Backend, database, model and feature-store health |
| POST | `/predict` | Predict for a student (validated input) – saves the student + prediction |
| POST | `/predict/student/{student_id}` | Predict using features fetched from the **Feast online store** |
| GET | `/features/{student_id}` | Online feature retrieval (Feast) |
| GET | `/predictions`, `/predictions/{id}` | Prediction history / details |
| DELETE | `/predictions?confirm=true` | Clear prediction history |
| GET / POST | `/students` | List (search, filter, sort, paging) / add a student |
| GET / DELETE | `/students/{student_id}` | Student detail with history / delete |
| GET | `/analytics` | Dashboard KPIs, charts, insights (`start_date`, `end_date`, `academic_year`) |
| GET | `/model/metrics` | Real held-out evaluation (metrics, confusion matrix, candidates, calibration, importance) |
| GET | `/model/info` | Model metadata, features used/unavailable, registry version |
| POST | `/model/reload` | Reload the champion model |
| GET | `/experiments` | MLflow runs and registered model versions |
| GET | `/pipeline/status` | Stage execution records (+ `check_dvc=true` for `dvc status`) |
| GET | `/pipeline/logs/{stage}` | Stage log |
| POST | `/pipeline/run` | Start `dvc repro` in the background |
| GET | `/monitoring` | Volume, latency, confidence, class mix, PSI drift |
| GET / POST | `/datasets`, `/datasets/upload` | List / upload CSV (mapping + validation report) |
| POST | `/datasets/{id}/activate`, `/datasets/activate-builtin` | Choose the training dataset (edits `params.yaml`) |
| POST | `/datasets/{id}/batch-predict` | Predict every row of an uploaded file |

Configuration lives in environment variables; see [backend/.env.example](backend/.env.example) and
[frontend/.env.example](frontend/.env.example).

## Testing

```bat
scripts\windows\run_tests.bat
```

* **33 pytest tests** ([tests/test_ml.py](tests/test_ml.py), [backend/tests/test_api.py](backend/tests/test_api.py)):
  - mapping layer, validation, feature engineering, and leakage guards (no target in features, no student in both
    splits)
  - every API endpoint, input validation, and the database CRUD operations
  - model loading, prediction determinism and monotonic sanity
  - dataset upload and batch prediction, MLflow experiments, Feast online retrieval, pipeline status and logs, and
    error handling
* **7 Vitest tests** ([frontend/src/test/app.test.jsx](frontend/src/test/app.test.jsx)): form validation, navigation,
  and table search/filter/empty state.

## Project structure

```
├── backend/                FastAPI app (app/), tests, .env.example
├── frontend/               React + Vite + Tailwind app
├── ml/                     schema, mapping, validation, features, feature-store helpers
│   └── stages/             DVC stages: ingest, validate, preprocess, featurize, train, evaluate, register
├── feature_repo/           Feast repository (feature_store.yaml, features.py)
├── data/
│   ├── raw/uci.dvc         DVC pointer to the UCI dataset
│   ├── synthetic/*.dvc     DVC pointer to the SYNTHETIC development dataset
│   ├── samples/            small SYNTHETIC sample for batch-prediction demos
│   └── uploads/            user uploads (git-ignored)
├── models/                 model + metadata (DVC outputs)
├── reports/                metrics & stage reports (DVC metrics)
├── scripts/                dataset download / synthetic generator, windows/*.bat helpers
├── docs/                   Git workflow, screenshots
├── dvc.yaml · dvc.lock · params.yaml · requirements.txt · pytest.ini
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Dashboard shows "API offline" | Start the backend; check `frontend/.env → VITE_API_BASE_URL` |
| `503 Model is not loaded` | Run the pipeline (`run_pipeline.bat`), then *Model Monitoring → Reload model* |
| `An Application Control policy has blocked this file` | See the Smart App Control note in §10 |
| Blank page after an interrupted `npm run dev` | Delete `frontend\node_modules\.vite` and restart |
| `dvc` not recognised | Use `python -m dvc …` with `.venv\Scripts` on PATH |

## Data licence and privacy

* UCI Student Performance dataset: P. Cortez and A. Silva, *Using Data Mining to Predict Secondary School Student
  Performance*, 2008. UCI Machine Learning Repository, CC BY 4.0, doi:10.24432/C5TG7T. The records are anonymised.
* Datasets, uploads, databases and models are **excluded from Git** (`.gitignore`). Data is versioned with DVC,
  and uploaded files stay in `data/uploads/` on the local machine.
