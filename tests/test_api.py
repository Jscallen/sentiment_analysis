import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200

def test_predict():
    r = client.post("/predict", json={"text": "C'est incroyable"})
    assert r.status_code == 200
    assert "sentiment" in r.json()
