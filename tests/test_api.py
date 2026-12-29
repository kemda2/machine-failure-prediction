import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api
from train import FEATURES, build_model

VALID_READING = {
    "type": "L",
    "air_temperature": 300.0,
    "process_temperature": 310.0,
    "rotational_speed": 1400,
    "torque": 55.0,
    "tool_wear": 210,
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API client that uses a small model trained on random data."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((200, len(FEATURES))), columns=FEATURES)
    y = (X["torque"] > 0.5).astype(int)
    path = tmp_path / "model.joblib"
    joblib.dump(build_model().fit(X, y), path)
    monkeypatch.setattr(api, "MODEL_PATH", path)
    with TestClient(api.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_probability(client):
    response = client.post("/predict", json=VALID_READING)
    assert response.status_code == 200
    assert 0 <= response.json()["failure_probability"] <= 1


@pytest.mark.parametrize(
    "change",
    [
        {"type": "X"},
        {"air_temperature": 25},  # Celsius sent instead of Kelvin
        {"torque": -5},
        {"tool_wear": "unknown"},
    ],
)
def test_invalid_values_are_rejected(client, change):
    response = client.post("/predict", json={**VALID_READING, **change})
    assert response.status_code == 422


def test_missing_field_is_rejected(client):
    reading = {k: v for k, v in VALID_READING.items() if k != "torque"}
    response = client.post("/predict", json=reading)
    assert response.status_code == 422

def test_home_redirects_to_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"
