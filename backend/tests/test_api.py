"""API tests (FastAPI TestClient against a temporary SQLite database and the trained model)."""
import io

import pytest

from ml import feature_store as fs

STUDENT = {
    "student_id": "TEST-001", "student_name": "Test Student",
    "study_hours_per_week": 3, "attendance_pct": 62, "previous_marks": 35,
    "assignments_completed_pct": 55, "sleep_hours_per_day": 5,
    "extracurricular_level": "No Activity", "family_income_category": "Low",
}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["database"] == "ok"
    assert body["model_loaded"] is True


def test_predict_returns_real_model_output(client):
    r = client.post("/predict", json=STUDENT)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["predicted_result"] in ("Pass", "At Risk")
    assert 0 <= body["probability_at_risk"] <= 1
    assert body["confidence"] == pytest.approx(max(body["probability_at_risk"], 1 - body["probability_at_risk"]),
                                               abs=1e-3)
    assert {c["feature"] for c in body["contributions"]} == set(body["features_used"])
    assert body["recommendations"]
    # deterministic: same input -> same probability
    again = client.post("/predict", json={**STUDENT, "save_student": False}).json()
    assert again["probability_at_risk"] == body["probability_at_risk"]


def test_low_indicators_are_riskier_than_high_ones(client):
    weak = client.post("/predict", json={**STUDENT, "save_student": False}).json()
    strong = client.post("/predict", json={**STUDENT, "save_student": False, "previous_marks": 90,
                                           "attendance_pct": 98, "study_hours_per_week": 12}).json()
    assert strong["probability_at_risk"] < weak["probability_at_risk"]


@pytest.mark.parametrize("patch,field", [
    ({"attendance_pct": 140}, "attendance_pct"),
    ({"previous_marks": -1}, "previous_marks"),
    ({"extracurricular_level": "Sometimes"}, "extracurricular_level"),
    ({"student_name": "A"}, "student_name"),
    ({"student_id": "bad id!"}, "student_id"),
])
def test_predict_validation(client, patch, field):
    r = client.post("/predict", json={**STUDENT, **patch})
    assert r.status_code == 422
    assert any(e["field"] == field for e in r.json()["errors"])


def test_predict_rejects_unknown_fields(client):
    assert client.post("/predict", json={**STUDENT, "result": "Pass"}).status_code == 422


def test_prediction_history_saved(client):
    r = client.get("/predictions", params={"student_id": "TEST-001"})
    assert r.status_code == 200 and r.json()["total"] >= 1
    pid = r.json()["items"][-1]["id"]  # oldest = the first prediction made for TEST-001
    detail = client.get(f"/predictions/{pid}").json()
    assert detail["inputs"]["attendance_pct"] == 62
    assert client.get("/predictions/999999").status_code == 404


def test_students_crud(client):
    new = {**STUDENT, "student_id": "TEST-002", "student_name": "Second Student"}
    r = client.post("/students", json=new)
    assert r.status_code == 201 and r.json()["name"] == "Second Student"
    assert client.post("/students", json=new).status_code == 409
    listing = client.get("/students", params={"search": "Second"}).json()
    assert listing["total"] == 1
    assert client.get("/students/TEST-002").json()["predictions"] == []
    assert client.delete("/students/TEST-002").status_code == 200
    assert client.get("/students/TEST-002").status_code == 404


def test_students_filter_by_latest_result(client):
    r = client.get("/students", params={"result": "Not predicted"})
    assert r.status_code == 200
    assert all(s["latest_result"] is None for s in r.json()["items"])


def test_analytics_reflect_predictions(client):
    before = client.get("/analytics").json()["kpis"]["students_predicted"]
    client.post("/predict", json={**STUDENT, "student_id": "TEST-003"})
    data = client.get("/analytics").json()
    assert data["kpis"]["students_predicted"] == before + 1
    assert data["recent_predictions"][0]["student_id"] == "TEST-003"
    assert data["charts"]["feature_importance"]
    assert client.get("/analytics", params={"academic_year": "bad"}).status_code == 422
    assert client.get("/analytics", params={"start_date": "2026-02-01", "end_date": "2026-01-01"}).status_code == 422


def test_model_endpoints(client):
    metrics = client.get("/model/metrics").json()
    assert metrics["available"] and 0 <= metrics["summary"]["accuracy"] <= 1
    assert len(metrics["candidates"]) == 4
    info = client.get("/model/info").json()
    assert info["loaded"] and info["features_used"]
    assert "result" not in info["features_used"]


def test_experiments_from_mlflow(client):
    body = client.get("/experiments").json()
    assert body["available"] is True
    assert body["training_sessions"] and body["model_versions"]
    assert any(v["alias"] == "champion" for v in body["model_versions"])


def test_pipeline_status_and_logs(client):
    body = client.get("/pipeline/status").json()
    assert [s["key"] for s in body["stages"]] == ["ingest", "validate", "preprocess", "featurize", "train",
                                                  "evaluate", "register", "deploy"]
    assert body["stages"][-1]["status"] == "success"  # the app loaded a model on startup
    assert client.get("/pipeline/logs/train").status_code == 200
    assert client.get("/pipeline/logs/unknown").status_code == 404
    assert client.post("/pipeline/run").status_code == 403  # disabled in tests


def test_dataset_upload_validation_and_batch_predict(client, monkeypatch):
    csv = ("student_id,student_name,study_hours_per_week,attendance_pct,previous_marks\n"
           "B1,Batch One,8,90,75\nB2,Batch Two,2,55,30\n")
    r = client.post("/datasets/upload", files={"file": ("batch.csv", io.BytesIO(csv.encode()), "text/csv")})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["mapping"]["profile"] == "canonical" and body["n_rows"] == 2
    ds = body["id"]
    assert client.post(f"/datasets/{ds}/activate").status_code == 403  # retraining disabled in tests
    from backend.app import settings
    monkeypatch.setattr(settings, "ALLOW_PIPELINE_RUN", True)
    assert client.post(f"/datasets/{ds}/activate").status_code == 422  # no labels -> not for training
    monkeypatch.setattr(settings, "ALLOW_PIPELINE_RUN", False)
    res = client.post(f"/datasets/{ds}/batch-predict").json()
    assert res["predicted"] == 2
    assert client.get("/students/B2").json()["predictions"][0]["source"] == f"batch:{ds}"
    assert client.delete(f"/datasets/{ds}").status_code == 200


def test_dataset_upload_rejects_bad_files(client):
    assert client.post("/datasets/upload", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/datasets/upload", files={"file": ("x.csv", b"   ", "text/csv")}).status_code == 422


def test_monitoring(client):
    body = client.get("/monitoring").json()
    assert body["model_ready"] and body["total_predictions"] >= 1
    assert body["latency"]["p50_ms"] > 0


@pytest.mark.skipif(not fs.available(), reason="feature store not initialised")
def test_feast_online_retrieval(client):
    body = client.get("/features/UCI-POR-0001").json()
    assert body["found"] and body["feature_view"] == "student_academic_features"
    r = client.post("/predict/student/UCI-POR-0001")
    assert r.status_code == 200 and r.json()["feature_source"] == "Feast online store"
    assert client.get("/features/NOT-A-STUDENT").status_code == 404


def test_clear_predictions_requires_confirmation(client):
    assert client.delete("/predictions").status_code == 400
    assert client.delete("/predictions", params={"confirm": True}).json()["deleted"] >= 1


def test_student_ids_with_slashes_can_be_viewed_and_deleted(client):
    """Regression: IDs like 'CS/2024/01' pass validation, so every student route must accept them."""
    sid = "CS/2024/01"
    assert client.post("/predict", json={**STUDENT, "student_id": sid}).status_code == 200
    r = client.get(f"/students/{sid}")
    assert r.status_code == 200 and r.json()["student_id"] == sid
    assert client.delete(f"/students/{sid}").json()["deleted_student"] == sid
    assert client.get(f"/students/{sid}").status_code == 404


def test_predict_requires_every_input_the_model_uses(client):
    """Regression: an empty request used to return a confident 'Pass' built from imputed medians."""
    r = client.post("/predict", json={"student_id": "EMPTY-1", "student_name": "No Data"})
    assert r.status_code == 422
    used = set(client.get("/model/info").json()["features_used"])
    assert {e["field"] for e in r.json()["errors"]} == used
    # inputs the model does NOT use stay optional
    only_used = {k: v for k, v in STUDENT.items() if k in used or k in ("student_id", "student_name")}
    assert client.post("/predict", json={**only_used, "save_student": False}).status_code == 200


def test_prediction_reports_threshold_and_out_of_range_inputs(client):
    info = client.get("/model/info").json()
    body = client.post("/predict", json={**STUDENT, "save_student": False}).json()
    assert body["decision_threshold"] == info["decision_threshold"]
    expected = "At Risk" if body["probability_at_risk"] >= body["decision_threshold"] else "Pass"
    assert body["predicted_result"] == expected
    if "attendance_pct" in info["features_used"]:
        low = info["training_ranges"]["attendance_pct"]["min"] - 10
        flagged = client.post("/predict", json={**STUDENT, "save_student": False, "attendance_pct": low}).json()
        assert [x["feature"] for x in flagged["inputs_outside_training_range"]] == ["attendance_pct"]
