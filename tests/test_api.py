"""Schema, inference integrity and error-handling tests for the API."""
import json
import shutil

import pandas as pd
import pytest

from serving.predictor import Predictor


def test_health(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_single_prediction_contract(client, tx):
    r = client.post("/predict", json=tx)
    assert r.status_code == 200
    p = r.get_json()["predictions"][0]
    assert set(p) == {"transaction_id", "fraud_probability", "flag_for_review", "threshold", "source", "warnings"}
    assert 0 <= p["fraud_probability"] <= 1 and p["source"] == "model"
    assert "X-Process-Time-ms" in r.headers


def test_api_matches_offline_model(client, tx, artifact_dir):
    """The served score must equal the score of the same pipeline used offline."""
    served = client.post("/predict", json=tx).get_json()["predictions"][0]["fraud_probability"]
    offline = Predictor(artifact_dir).model.predict_proba(pd.DataFrame([tx]))[:, 1][0]
    assert served == pytest.approx(offline, abs=1e-6)


def test_batch_keeps_order_and_ids(client, tx):
    batch = [{**tx, "transaction_id": f"id-{i}", "amount": 50.0 + i * 100} for i in range(20)]
    preds = client.post("/predict", json={"transactions": batch}).get_json()["predictions"]
    assert [p["transaction_id"] for p in preds] == [b["transaction_id"] for b in batch]


def test_high_risk_scores_above_low_risk(client, tx):
    low = client.post("/predict", json=tx).get_json()["predictions"][0]["fraud_probability"]
    high = client.post("/predict", json={**tx, "amount": 3000.0, "account_age_days": 3}).get_json()
    assert high["predictions"][0]["fraud_probability"] > low


@pytest.mark.parametrize("change", [
    {"amount": -1}, {"amount": 0}, {"amount": "abc"}, {"quantity": 0}, {"quantity": 2.5},
    {"account_age_days": -5}, {"transaction_date": "not a date"}, {"unexpected": 1},
])
def test_malformed_payloads_rejected_with_422(client, tx, change):
    r = client.post("/predict", json={**tx, **change})
    assert r.status_code == 422
    assert r.get_json()["error"] == "validation failed"


def test_missing_required_field(client, tx):
    tx.pop("amount")
    r = client.post("/predict", json=tx)
    assert r.status_code == 422 and r.get_json()["detail"][0]["loc"] == ["amount"]


def test_transport_errors(client):
    assert client.post("/predict", data="{oops", content_type="application/json").status_code == 400
    assert client.post("/predict", data="x", content_type="text/plain").status_code == 415
    assert client.get("/predict").status_code == 405
    assert client.get("/nope").status_code == 404
    assert client.post("/predict", json={"transactions": []}).status_code == 422


def test_missing_and_unseen_values_still_scored(client, tx):
    r = client.post("/predict", json={"transaction_id": "m", "amount": 99.0, "quantity": 1,
                                      "payment_method": "crypto wallet"})
    assert r.status_code == 200
    w = r.get_json()["predictions"][0]["warnings"]
    assert any("not seen in training" in x for x in w) and any("account_age_days missing" in x for x in w)


def test_fallback_when_model_file_is_broken(tmp_path, artifact_dir, tx):
    from serving.app import create_app
    for f in artifact_dir.glob("*.json"):
        shutil.copy(f, tmp_path)
    (tmp_path / "model.joblib").write_bytes(b"broken")
    c = create_app(artifact_dir=tmp_path, request_log=False).test_client()
    assert c.get("/health").get_json()["status"] == "degraded"
    p = c.post("/predict", json=tx).get_json()["predictions"][0]
    assert p["source"] == "fallback"
    rates = json.loads((artifact_dir / "metadata.json").read_text())["fallback_rates"]
    assert p["fraud_probability"] == pytest.approx(rates["big=0,new=0"], abs=1e-6)


def test_metrics_endpoint_counts(client, tx):
    client.post("/predict", json=tx)
    client.post("/predict", json={**tx, "amount": -1})
    m = client.get("/metrics").get_json()
    assert m["requests"] >= 2 and "422" in m["responses_by_status"]
