from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from riskplatform.api import create_app, default_threshold
from riskplatform.threshold import threshold_for

MODEL_DIR = str(Path(__file__).parents[1] / "models")

# Looks like the top test flags: ACH, no sender history, new receiver.
RISKY = {
    "transaction_id": "t-1", "payment_format": "ACH", "payment_currency": "US Dollar",
    "amount_paid": 12500.0, "sent_count_1h": 0, "sent_count_24h": 0,
    "amount_vs_avg": None, "is_new_receiver": 1, "is_cross_currency": 0,
    "received_count_24h": 3, "received_unique_senders_24h": 3,
    "received_amount_vs_avg": None,
}
ROUTINE = {
    **RISKY, "transaction_id": "t-2", "payment_format": "Cheque", "amount_paid": 80.0,
    "sent_count_24h": 4, "amount_vs_avg": 1.0, "is_new_receiver": 0,
    "received_amount_vs_avg": 1.0,
}


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(MODEL_DIR, threshold=0.5))


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and len(body["model_version"]) == 12
    assert body["alert_threshold"] == 0.5


def test_score_shape_and_threshold(client):
    body = client.post("/score", json=RISKY).json()
    assert body["transaction_id"] == "t-1"
    assert 0 <= body["score"] <= 1
    assert body["flagged"] == (body["score"] >= 0.5)
    assert body["reasons"] and all("(+" in r for r in body["reasons"])


def test_risky_scores_above_routine(client):
    risky = client.post("/score", json=RISKY).json()["score"]
    routine = client.post("/score", json=ROUTINE).json()["score"]
    assert risky > routine


def test_unknown_category_still_scores(client):
    response = client.post("/score", json={**RISKY, "payment_currency": "Dogecoin"})
    assert response.status_code == 200


@pytest.mark.parametrize("change", [{"amount_paid": -5}, {"is_new_receiver": 2}, {"sent_count_1h": None}])
def test_bad_input_is_rejected(client, change):
    assert client.post("/score", json={**RISKY, **change}).status_code == 422


def test_threshold_for_alert_budget():
    scores = np.array([0.9, 0.1, 0.8, 0.3, 0.7, 0.2])
    assert threshold_for(scores, days=2, per_day=1) == 0.8        # top 2 over 2 days
    assert threshold_for(scores, days=1, per_day=100) == 0.1      # never past the end


def test_default_threshold(monkeypatch):
    monkeypatch.delenv("ALERT_THRESHOLD", raising=False)
    assert 0 < default_threshold(MODEL_DIR) < 1                   # from models/threshold.json
    monkeypatch.setenv("ALERT_THRESHOLD", "0.42")
    assert default_threshold(MODEL_DIR) == 0.42
