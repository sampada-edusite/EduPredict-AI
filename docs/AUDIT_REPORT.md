# EduPredict AI: Project Audit Report

**Audit date:** 21 December 2026 · **Commit audited:** `6f7ed87` (branch `main`)

This audit was done **before any change** was made. Every finding below comes from running the project
(tests, `dvc status`, a production build, live API calls and a scratch ML experiment), not from reading code
alone.

---

## 1. Overall health (measured, before changes)

| Check | Result |
|---|---|
| Python tests (`pytest`) | **33 / 33 pass** |
| Frontend tests (`vitest`) | **7 / 7 pass** |
| Frontend production build (`vite build`) | builds in 3.5 s |
| `dvc status` | "Data and pipelines are up to date" |
| API smoke test (health, predict, analytics, monitoring, experiments, pipeline) | all 200 OK |
| Secrets in tracked files / Git history | **none found**; `.env` files are git-ignored and contain only local defaults |
| Git remote (GitHub) | **not configured**: the repository exists only on this computer |

**Verdict:** the project is in good working order and the architecture is sound. It does not need a
rebuild. The problems below are specific and fixable.

## 2. Project structure (what exists)

| Layer | Location | Notes |
|---|---|---|
| Frontend | `frontend/` | React 19 + Vite 7 + Tailwind 4, 10 pages, Axios client, Recharts |
| Backend | `backend/app/` | FastAPI, 2 routers (`core`, `mlops`), Pydantic validation, SQLite via `sqlite3` |
| ML pipeline | `ml/`, `ml/stages/` | 7 DVC stages: ingest, validate, preprocess, featurize, train, evaluate, register |
| Feature store | `feature_repo/` | Feast: entity `student`, feature view `student_academic_features`, SQLite online store |
| Experiment tracking | `mlflow.db`, `mlartifacts/` | MLflow 3: nested runs per algorithm, registry with `champion` alias |
| Data versioning | `.dvc/`, `data/raw/uci.dvc`, `dvc.yaml`, `dvc.lock`, `params.yaml` | local DVC remote `../dvc-storage` |
| Monitoring | `backend/app/monitoring.py` | PSI drift per feature against the training distribution |
| Dataset | UCI Student Performance (real, CC BY 4.0), 1,044 rows → 835 train / 209 test | plus a clearly labelled SYNTHETIC dev set |

## 3. Findings

Severity: 🔴 high (wrong behaviour a user or examiner will notice) · 🟠 medium · 🟡 low / housekeeping

### 3.1 Machine learning

| # | Sev | Finding | Evidence |
|---|---|---|---|
| ML-1 | 🔴 | **The served model ignores 3 of its 4 inputs.** The selected Decision Tree (depth 3) splits only on *Previous Marks*. Changing attendance from 20 % to 95 % or study hours from 0 to 40 gives exactly the same risk (1.8 %). The app can return only ~7 distinct probabilities. The "contributing features" panel and the attendance/study recommendations therefore don't match what the model does. | Live API probe; permutation importance of attendance, study hours and extracurricular = 0.000 |
| ML-2 | 🔴 | **Model selection rested on one noisy CV split.** Selection used a single 5-fold CV. The Decision Tree's F1 lead (0.760 vs 0.713) is inside one standard deviation (±0.073). With 3 × 5 repeated grouped CV, its F1 falls to 0.719, level with Logistic Regression (0.715). | Scratch experiment (`train` split only) |
| ML-3 | 🟠 | **Selection metric doesn't match what the app shows.** The app shows a *probability*, but models are ranked by F1 at a fixed 0.5 cut-off. A threshold-independent metric (ROC-AUC) fits a probability-producing system better. The cut-off should then be chosen separately, on out-of-fold training predictions. | `ml/stages/train.py` |
| ML-4 | 🟠 | **Decision threshold is hard-coded to 0.5** and never tuned. With class imbalance (22 % At Risk), 0.5 is arbitrary. | `models/metadata.json → decision_threshold` |
| ML-5 | 🟡 | `evaluate.py` builds the classification report with a hard-coded `0.5` instead of the model's threshold. This bug is invisible today but becomes wrong as soon as the threshold changes. | `ml/stages/evaluate.py` |
| ML-6 | ✅ | **Leakage controls are correct:** G2/G3 are never inputs; imputation, encoding and scaling sit inside the pipeline and are fitted on train only; the split is grouped so the same student is never in train and test (overlap = 0); the test set is not used for selection. | Code + `reports/preprocess_report.json` |
| ML-7 | ✅ | **Data quality:** 0 duplicates and 0 missing values in the 4 available features. The 3 features absent from UCI (assignments, sleep, income) are honestly reported as unavailable and excluded. | `reports/preprocess_report.json` |

### 3.2 Backend (FastAPI)

| # | Sev | Finding | Evidence |
|---|---|---|---|
| BE-1 | 🔴 | **Students whose ID contains `/` can be created but never viewed or deleted.** Validation allows `/` (e.g. `CS/2024/01`), but `GET`/`DELETE /students/{id}` return 404 for them. | Live probe: predict → 200, get → 404, delete → 404 |
| BE-2 | 🟠 | **`/predict` accepts a request with no academic data at all** and answers "Pass, 95 % confidence" from imputed medians. The web form blocks this, but Swagger, scripts or a future client don't. | Live probe |
| BE-3 | 🟠 | **Not deployment-ready.** `requirements.txt` pulls in DVC, MLflow and Feast (the venv is 919 MB), which free hosting tiers can't hold. The API only needs a small subset to *serve*. There is no Dockerfile or hosting config, CORS defaults allow localhost only, and pipeline runs and dataset activation (which edit `params.yaml`) are enabled by default. | `requirements.txt`, `settings.py` |
| BE-4 | 🟡 | Re-using a student ID with a different name silently renames the student. This is documented behaviour in the form tooltip, so it is kept. | Live probe |
| BE-5 | 🟡 | No authentication. That's fine for a local demo, but it matters once deployed: `DELETE /predictions?confirm=true` would be public. | `routers/core.py` |

### 3.3 Frontend

| # | Sev | Finding |
|---|---|---|
| FE-1 | ✅ | Frontend is data-driven: model name, metrics, features used and categories all come from the API. No numbers are hard-coded. |
| FE-2 | 🟡 | The result card doesn't show which decision threshold was applied. Once the threshold is tuned (ML-4), users need to see it to understand "52 % risk → Pass". |
| FE-3 | 🟡 | The `charts` bundle is 504 kB (Recharts). It works; it's only a build-size warning. |

### 3.4 MLOps

| Component | Status | Notes |
|---|---|---|
| Git | 🟠 | Works locally (3 commits, `main` + `develop`). **No GitHub remote yet.** |
| DVC (7 stages) | ✅ | `dvc.yaml`, `dvc.lock`, `params.yaml`; data tracked via `.dvc` files; local remote. |
| Feast | ✅ | Offline retrieval (point-in-time join) feeds training; online store serves `/features/{id}` and `/predict/student/{id}`. |
| MLflow | ✅ | Nested runs per algorithm, registered model with `champion` alias, version 3 currently served. |
| PSI monitoring | ✅ | Correct PSI formula, 10 quantile bins from training data, 30-sample minimum. |
| Train/serve consistency | ✅ | One `sklearn.Pipeline` (feature engineering + preprocessing + model) is saved and served. The API builds inputs from `metadata.features_used`. |

## 4. Cleanup candidates (nothing deleted yet; needs your approval)

| Item | Size | Tracked in Git? | Referenced by | Proposal |
|---|---|---|---|---|
| `logs/*.log`, `logs/pipeline/*.log` | 36 KB | no (ignored) | pipeline page reads `logs/pipeline/` | delete the 3 old dev-server logs in `logs/`; **keep** `logs/pipeline/` (regenerated) |
| `.pytest_cache/` | tiny | no | nothing | delete (regenerated) |
| `frontend/dist/` | ~1 MB | no | nothing (build output) | delete (regenerated by `npm run build`) |
| `data/uploads/8796a25e_sample_batch_SYNTHETIC.csv` | small | no | a `datasets` DB row | **keep**: it backs a dataset record in your database |
| `docs/screenshots/` vs `documentation/screenshots/` | 1–2 MB | first tracked, second not | README uses `docs/`; old report uses `documentation/` | keep `docs/screenshots/` (refreshed); decide whether `documentation/` (old report tooling) is committed or archived |
| `EduPredict_AI_Project_Report.docx/.pdf` (root, untracked) | 2.5 MB | no | nothing | keep locally (your earlier report); exclude from Git or move to `documentation/` |
| `mlartifacts/` older run folders | 42 MB | no (ignored) | MLflow runs | **keep**: deleting breaks MLflow run history |

## 5. Plan (phases, each tested before the next)

1. **Backup**: a full copy of databases, models, reports and untracked documents, plus a Git tag.
2. **ML**: repeated grouped CV (3 × 5), select by CV ROC-AUC, tune the decision threshold on out-of-fold
   *training* predictions, fix ML-5, retrain with `dvc repro`, and report old vs new results honestly.
3. **Backend**: fix BE-1 and BE-2; add a slim serving requirements file, a Dockerfile and production
   settings (BE-3).
4. **Frontend**: show the decision threshold on the result card (FE-2). No redesign.
5. **Cleanup**: only the approved items from §4.
6. **GitHub + deployment**: needs your GitHub and hosting accounts.
7. **Documentation**: refresh the README and create `EduPredict_AI_Complete_Project_Guide.pdf`.
