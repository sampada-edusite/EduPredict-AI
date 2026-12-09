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
