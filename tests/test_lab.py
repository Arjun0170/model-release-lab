import hashlib
import json
import subprocess
import sys

from fastapi.testclient import TestClient

from release_lab.api import app
from release_lab.drift import report
from release_lab.train import train


def test_gate_and_reproducibility(tmp_path):
    first = train(tmp_path)
    assert first["gate"]["passed"]
    model_path = tmp_path / "model.joblib"
    before = hashlib.sha256(model_path.read_bytes()).hexdigest()
    rejected = train(tmp_path, min_auc=1.1)
    assert not rejected["gate"]["passed"]
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == before
    assert json.loads((tmp_path / "evaluation.json").read_text()) == rejected
    assert train(tmp_path) == first


def test_cli_gate_exit(tmp_path):
    result = subprocess.run([sys.executable, "-m", "release_lab.train", "--output", str(tmp_path),
                             "--min-auc", "1.1"], capture_output=True, text=True)
    assert result.returncode == 1
    assert not (tmp_path / "model.joblib").exists()
    assert not json.loads((tmp_path / "evaluation.json").read_text())["gate"]["passed"]


def test_drift_demo():
    clean = report(0, 0.5)
    shifted = report(1.5, 0.5)
    assert not clean["alert"]
    assert shifted["alert"]
    assert shifted["features"][0]["alert"]
    assert shifted == report(1.5, 0.5)


def test_api(tmp_path, monkeypatch):
    train(tmp_path)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.joblib"))
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ready"}
        assert client.get("/metadata").json()["gate"]["passed"]
        response = client.post("/predict", json={"features": [0] * 8})
        assert response.status_code == 200
        assert 0 <= response.json()["probability"] <= 1
        assert client.post("/predict", json={"features": [0]}).status_code == 422
        assert client.post("/predict", json={"features": [0] * 8, "extra": 1}).status_code == 422
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json={"features": [0] * 8}).status_code == 503
