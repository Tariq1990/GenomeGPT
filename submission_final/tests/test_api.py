import os

os.environ["GENOMEGPT_TEST_MODE"] = "1"

from fastapi.testclient import TestClient

import phd_novel_model.src.api_server as api_server


client = TestClient(api_server.app)


def test_health_check():
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("status") == "active"


def test_predict_and_history():
    payload = {
        "patient_id": "TEST-001",
        "name": "Test User",
        "dna": "ATCGATCG",
        "bmi": 26.5,
        "age": 40,
        "hba1c": 5.8,
        "family_history": 1,
        "sedentary_hours": 3.0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "final_risk_score" in data
    assert data.get("status") == "success"

    history = client.get("/patients?limit=1")
    assert history.status_code == 200
    items = history.json().get("items", [])
    assert isinstance(items, list)


def test_export_csv():
    resp = client.get("/patients/export?limit=1")
    assert resp.status_code == 200
    assert "text/csv" in resp.headers.get("content-type", "")
    assert "id,patient_id" in resp.text
