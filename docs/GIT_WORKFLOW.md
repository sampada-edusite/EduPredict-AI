# Git branching workflow – EduPredict AI

This is a lightweight *Git Flow* variant for a small team or academic project.

| Branch | Purpose | Merges into |
|---|---|---|
| `main` | Always releasable. Each merge is a demo-ready version (tag `v1.0`, `v1.1`, …) | – |
| `develop` | Integration branch for finished features | `main` (release) |
| `feature/<topic>` | One feature or fix, e.g. `feature/feast-online-store`, `fix/upload-validation` | `develop` |
| `experiment/<name>` | ML experiments (new features or params); keep when results are worth it | `develop` |

## Day-to-day commands

```bat
:: start a feature from develop
git checkout develop
git pull
git checkout -b feature/model-monitoring

:: commit small, meaningful steps
git add backend/app/monitoring.py frontend/src/pages/Monitoring.jsx
git commit -m "Add PSI drift monitoring endpoint and page"

:: keep up to date, then publish and open a pull request into develop
git fetch origin
git rebase origin/develop
git push -u origin feature/model-monitoring
```

## ML experiments with Git + DVC

Parameters and pipeline definitions are in Git, and data/model artifacts are in DVC, so an experiment is just a branch:

```bat
git checkout -b experiment/cv10
:: edit params.yaml  (training.cv_folds: 10)
python -m dvc repro
python -m dvc metrics diff develop      :: compare test metrics with develop
git add params.yaml dvc.lock
git commit -m "Experiment: 10-fold CV"
python -m dvc push                      :: upload the new artifacts to the DVC remote
```

Every MLflow run is also tagged with the data source and parameters, so you can compare branches in the MLflow UI.

## Release

```bat
git checkout main
git merge --no-ff develop
git tag -a v1.0 -m "EduPredict AI v1.0"
git push origin main --tags
```

## Rules

* Never commit datasets, uploaded student files, `*.db`, `.env` or model binaries. `.gitignore` enforces this, and
  data goes through DVC.
* Commit `dvc.lock` together with code or parameter changes, so every commit is reproducible with
  `python -m dvc repro`.
* Run `scripts\windows\run_tests.bat` before opening a pull request.
* Write commit messages in the imperative mood ("Add …", "Fix …").
