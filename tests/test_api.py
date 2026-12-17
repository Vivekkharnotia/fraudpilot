import os

import pytest
from fastapi.testclient import TestClient

from fraudpilot.model import evaluate, fit
from fraudpilot.simulate import generate


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("root")
    (root / "models/production").mkdir(parents=True)
    (root / "data").mkdir()
    m = fit(generate(30000, 1), generate(10000, 2), {"max_iter": 100}, version="vtest")
    m.metrics = {"holdout": evaluate(m, generate(10000, 3))}
    m.save(root / "models/production/model.joblib")
    generate(3000, 4).to_parquet(root / "data/reference.parquet")
    os.environ["FRAUDPILOT_ROOT"] = str(root)
    os.environ["FRAUDPILOT_EVIDENCE"] = str(root / "evidence")
    from fraudpilot.serve.app import app

    with TestClient(app) as c:
        yield c


TXN = {"type": "TRANSFER", "amount": 50000, "hour": 2, "oldbalance_orig": 51000, "newbalance_orig": 1000,
       "oldbalance_dest": 0, "newbalance_dest": 0, "account_age_days": 20, "txns_last_24h": 3, "new_device": 1}


def test_health_and_predict(client):
    assert client.get("/health").json()["model_version"] == "vtest"
    r = client.post("/predict", json=TXN).json()
    assert 0 <= r["fraud_probability"] <= 1


def test_rejects_invalid_transaction(client):
    assert client.post("/predict", json={**TXN, "hour": 30}).status_code == 422


def test_demo_flow_and_metrics(client):
    client.post("/demo/reset")
    assert client.post("/demo/traffic?scenario=balance_bug&n=2000").status_code == 200
    s = client.post("/demo/check").json()
    assert s["alert"] and s["data_quality_issues"]
    assert "fraudpilot_predictions_total" in client.get("/metrics").text
    assert client.get("/").status_code == 200
    assert "FraudPilot API" in client.get("/docs").text
    assert client.get("/swagger").status_code == 200


def test_predict_returns_reasons_for_a_risky_payment(client):
    r = client.post("/predict", json=TXN).json()
    assert r["flagged"] and r["reasons"]
    assert any("balance" in x.lower() or "device" in x.lower() or "hour" in x.lower() for x in r["reasons"])


def test_demo_traffic_explains_flagged_payments(client):
    client.post("/demo/reset")
    r = client.post("/demo/traffic?scenario=baseline&n=2000").json()
    assert all(f["reasons"] for f in r["feed"] if f["flagged"])
    assert r["why_flagged"] and 0 < r["why_flagged"][0]["share"] <= 1
