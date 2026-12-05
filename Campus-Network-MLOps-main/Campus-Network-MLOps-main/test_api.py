
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict():
    payload = {
        "connected_users": 250,
        "bandwidth_capacity": 500,
        "current_bandwidth_usage": 420,
        "video_usage_pct": 75,
        "download_usage_pct": 65,
        "scheduled_exam": 1,
        "scheduled_users": 200
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["prediction"] in ["Congested", "Normal"]


def test_invalid_bandwidth():
    payload = {
        "connected_users": 250,
        "bandwidth_capacity": 500,
        "current_bandwidth_usage": 600,
        "video_usage_pct": 75,
        "download_usage_pct": 65,
        "scheduled_exam": 1,
        "scheduled_users": 200
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 400


def test_invalid_users():
    payload = {
        "connected_users": -10,
        "bandwidth_capacity": 500,
        "current_bandwidth_usage": 420,
        "video_usage_pct": 75,
        "download_usage_pct": 65,
        "scheduled_exam": 1,
        "scheduled_users": 200
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 422
