from types import SimpleNamespace
import mlflow

# GitHub 서버에는 내 MLflow가 없으므로 가짜 모델로 대신한다 (항상 0 = 악성)
fake = SimpleNamespace(predict=lambda rows: [0 for _ in rows])
mlflow.pyfunc.load_model = lambda uri: fake
mlflow.MlflowClient.get_model_version_by_alias = (
    lambda self, name, alias: SimpleNamespace(version="test"))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
GOOD = [{"features": [1.0] * 30}]
BAD = [{"features": [1.0] * 29}]

def test_health():
    assert client.get("/health").json()["status"] == "ok"

def test_predict():
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert r.json()["pred"] == ["malignant"]

def test_29_values_rejected():
    assert client.post("/predict", json=BAD).status_code == 422
