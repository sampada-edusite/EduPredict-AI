"""Unit tests for the ML package: mapping layer, validation, feature engineering, leakage guards."""
import json

import numpy as np
import pandas as pd
import pytest

from ml import config
from ml.features import FeatureEngineer, build_preprocessor, engineered_names
from ml.mapping import map_dataset, normalise_target, read_any_csv
from ml.schema import FEATURES, POSITIVE_CLASS, TARGET
from ml.synthetic import generate
from ml.validation import validate_frame


def uci_like(n=60):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "school": ["GP"] * n, "sex": rng.choice(["F", "M"], n), "age": rng.integers(15, 19, n),
        "address": "U", "famsize": "GT3", "Pstatus": "T", "Medu": 2, "Fedu": 2, "Mjob": "other",
        "Fjob": "other", "reason": "course", "nursery": "yes", "internet": "yes",
        "studytime": rng.integers(1, 5, n), "activities": rng.choice(["yes", "no"], n),
        "absences": rng.integers(0, 30, n), "G1": rng.integers(0, 21, n),
        "G2": rng.integers(0, 21, n), "G3": rng.integers(0, 21, n),
    })


def test_uci_mapping_is_explicit_about_missing_fields():
    out, info = map_dataset(uci_like(), "auto", source_name="t")
    assert info["profile"] == "uci_student_performance"
    assert set(info["unavailable_features"]) == {"assignments_completed_pct", "sleep_hours_per_day",
                                                 "family_income_category"}
    for f in info["unavailable_features"]:
        assert out[f].isna().all()
    assert out["previous_marks"].between(0, 100).all()
    assert set(out["extracurricular_level"]) <= {"Moderate", "No Activity"}
    assert set(out[TARGET]) <= {"Pass", "At Risk"}


def test_uci_mapping_never_uses_final_grades_as_inputs():
    raw = uci_like()
    out, _ = map_dataset(raw, "uci_student_performance")
    # previous_marks must come from G1 only (G2/G3 are target-adjacent)
    assert np.allclose(out["previous_marks"], raw["G1"] * 5)
    assert "G2" not in out and "G3" not in out


def test_canonical_mapping_accepts_aliases_and_literal_none(tmp_path):
    csv = tmp_path / "x.csv"
    csv.write_text("Student ID;Study Hours;Attendance;Previous Marks;Extracurricular;Outcome\n"
                   "A1;5;90;70;None;pass\nA2;2;60;40;High;fail\n", encoding="utf-8")
    out, info = map_dataset(read_any_csv(csv), "auto")
    assert info["profile"] == "canonical"
    assert list(out["extracurricular_level"]) == ["No Activity", "High"]
    assert list(out[TARGET]) == ["Pass", "At Risk"]
    assert "sleep_hours_per_day" in info["unavailable_features"]


def test_normalise_target():
    assert list(normalise_target(pd.Series(["PASS", "At-Risk", "fail", "?"])).fillna("nan")) == \
        ["Pass", "At Risk", "At Risk", "nan"]


def test_synthetic_data_is_labelled_as_synthetic():
    df = generate(n=100)
    assert (df["data_source"] == "SYNTHETIC").all()
    assert df["student_id"].str.startswith("SYN-").all()


def test_validation_flags_errors():
    df = generate(n=100).drop(columns=["data_source"])
    assert validate_frame(df)["passed"]
    bad = df.copy()
    bad[TARGET] = "Pass"  # single class
    report = validate_frame(bad)
    assert not report["passed"] and any("both_classes" in e for e in report["errors"])
    tiny = validate_frame(df.head(5))
    assert not tiny["passed"]


def test_feature_engineer_only_creates_features_from_available_inputs():
    assert engineered_names(["study_hours_per_week", "attendance_pct"]) == \
        ["effective_study_hours", "low_attendance_flag"]
    assert "engagement_index" in engineered_names(FEATURES)
    X = pd.DataFrame({"study_hours_per_week": [10.0], "attendance_pct": [50.0]})
    out = FeatureEngineer(list(X.columns)).fit(X).transform(X)
    assert out.loc[0, "effective_study_hours"] == 5.0 and out.loc[0, "low_attendance_flag"] == 1.0


def test_preprocessor_handles_missing_and_unknown_values():
    df = generate(n=80).drop(columns=["data_source"])
    prep = build_preprocessor(FEATURES, scale=True).fit(df[FEATURES])
    row = df[FEATURES].head(1).copy()
    row["sleep_hours_per_day"] = np.nan
    row["extracurricular_level"] = "Unseen"
    assert np.isfinite(prep.transform(row)).all()


# ---------------------------------------------------------------- artefacts of the last pipeline run
needs_pipeline = pytest.mark.skipif(not config.METADATA_FILE.exists(), reason="run `dvc repro` first")


@needs_pipeline
def test_trained_model_excludes_target_and_ids():
    meta = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
    assert set(meta["features_used"]) <= set(FEATURES)
    assert TARGET not in meta["features_used"] and "student_id" not in meta["features_used"]
    assert meta["positive_class"] == POSITIVE_CLASS


@needs_pipeline
def test_split_has_no_student_in_both_train_and_test():
    report = json.loads(config.PREPROCESS_REPORT.read_text(encoding="utf-8"))
    assert report.get("group_overlap_train_test", 0) == 0
    train, test = pd.read_csv(config.TRAIN_FILE), pd.read_csv(config.TEST_FILE)
    assert not set(train["student_id"]) & set(test["student_id"])


@needs_pipeline
def test_metrics_file_contains_real_evaluation():
    metrics = json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0.0 <= metrics[k] <= 1.0
    evaluation = json.loads(config.EVALUATION_REPORT.read_text(encoding="utf-8"))
    cm = evaluation["final_model"]["confusion_matrix"]
    assert sum(map(sum, cm["matrix"])) == evaluation["final_model"]["test_rows"]


def test_mapping_info_is_json_serialisable():
    """Regression: has_target was a numpy bool for canonical datasets and broke the ingest report."""
    _, info = map_dataset(generate(n=60).drop(columns=["data_source"]), "canonical")
    assert json.loads(json.dumps(info))["has_target"] is True


# ---------------------------------------------------------------- model-quality safeguards
def test_feature_engineer_clips_inputs_to_training_range():
    """The model must never extrapolate beyond the values it was trained on."""
    train = pd.DataFrame({"attendance_pct": [60.0, 80.0, 100.0], "previous_marks": [20.0, 50.0, 90.0]})
    fe = FeatureEngineer(list(train.columns), engineered=[]).fit(train)
    out = fe.transform(pd.DataFrame({"attendance_pct": [5.0, 70.0], "previous_marks": [100.0, np.nan]}))
    assert list(out["attendance_pct"]) == [60.0, 70.0]          # 5 % is raised to the training minimum
    assert out.loc[0, "previous_marks"] == 90.0                 # 100 is lowered to the training maximum
    assert np.isnan(out.loc[1, "previous_marks"])               # missing stays missing (imputed later)


def test_low_support_flags_are_not_created():
    from ml.features import supported_engineered
    few_low = pd.DataFrame({"attendance_pct": [70.0, 72.0] + [90.0] * 100})
    keep, dropped = supported_engineered(["attendance_pct"], few_low, min_support=20)
    assert "low_attendance_flag" not in keep and "low_attendance_flag" in dropped
    many_low = pd.DataFrame({"attendance_pct": [70.0] * 30 + [90.0] * 70})
    keep, _ = supported_engineered(["attendance_pct"], many_low, min_support=20)
    assert "low_attendance_flag" in keep


def test_repeated_cv_splits_are_grouped_and_distinct():
    from ml.stages.train import cv_splits
    df = generate(n=200).drop(columns=["data_source"]).drop_duplicates("student_id")
    y = (df[TARGET] == POSITIVE_CLASS).astype(int).values
    groups = np.repeat(np.arange(len(df) // 2 + 1), 2)[: len(df)]
    splits = cv_splits(df, y, groups, folds=5, seed=42, repeats=3)
    assert len(splits) == 15
    for tr, va in splits:
        assert not set(groups[tr]) & set(groups[va])              # a student never on both sides
    assert not np.array_equal(splits[0][1], splits[5][1])         # repeats use different shuffles


@needs_pipeline
def test_decision_threshold_was_tuned_on_training_data_only():
    meta = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
    t = meta["decision_threshold"]
    assert 0.0 < t < 1.0
    assert meta["threshold_tuning"]["threshold"] == t
    assert "out-of-fold" in meta["threshold_tuning"]["method"]
    assert "training" in meta["threshold_tuning"]["method"]


@needs_pipeline
def test_trained_model_risk_moves_in_the_expected_direction():
    """Sanity check: better marks or attendance must never raise the predicted risk."""
    import joblib
    meta = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
    model = joblib.load(config.MODEL_FILE)
    base = {f: None for f in meta["features_used"]}
    base.update({k: v for k, v in {"attendance_pct": 85.0, "previous_marks": 55.0,
                                   "extracurricular_level": "Low"}.items() if k in base})

    def risk(**change):
        row = pd.DataFrame([{**base, **change}])[meta["features_used"]]
        return model.predict_proba(row)[0, 1]

    if "previous_marks" in base:
        marks = [risk(previous_marks=m) for m in (10, 30, 50, 70, 90)]
        assert all(a >= b for a, b in zip(marks, marks[1:])), marks
    if "attendance_pct" in base:
        att = [risk(attendance_pct=a) for a in (60, 70, 80, 90, 100)]
        assert all(a >= b for a, b in zip(att, att[1:])), att
