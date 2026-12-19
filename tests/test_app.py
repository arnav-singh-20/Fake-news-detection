import pytest
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / "models" / "baseline_logreg.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="train a model first: python -m src.train_baselines")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_predict_shape(client):
    text = ("The city council voted on Tuesday to approve the new budget, officials said. " * 5).strip()
    r = client.post("/api/predict", json={"text": text}).json()
    assert r["label"] in {"FAKE", "REAL"}
    assert 0.0 <= r["p_fake"] <= 1.0
    assert isinstance(r["explanation"], list)


def test_too_short_rejected(client):
    assert client.post("/api/predict", json={"text": "hi"}).status_code == 422
