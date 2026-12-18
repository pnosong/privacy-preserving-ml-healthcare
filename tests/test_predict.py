"""Tests for POST /predict."""

import pytest


def test_predict_valid_request(client, sample_request):
    r = client.post("/predict", json=sample_request)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in [0, 1]
    assert 0.0 <= body["probability"] <= 1.0
    assert body["target"] == sample_request["target"]
    assert body["model_type"] == sample_request["model_type"]
    assert body["anonymisation_level"] == sample_request["anonymisation_level"]
    assert "request_id" in body
    assert body["latency_ms"] >= 0


def test_predict_partial_features(client, sample_request):
    """Missing features should be imputed, not rejected."""
    partial = dict(sample_request)
    partial["features"] = {"Albumin": 3.5}  # only 1 of 5 features
    r = client.post("/predict", json=partial)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in [0, 1]


def test_predict_unknown_target(client):
    r = client.post("/predict", json={
        "target": "nonexistent_target",
        "features": {"Albumin": 3.5},
    })
    assert r.status_code == 422  # Pydantic validation error


def test_predict_missing_artifact(client):
    """Valid target but no artifact exported for this combination."""
    r = client.post("/predict", json={
        "target": "label_sepsis",
        "model_type": "xgboost",
        "anonymisation_level": "none",
        "features": {"Albumin": 3.5},
    })
    assert r.status_code == 404


def test_predict_invalid_model_type(client):
    r = client.post("/predict", json={
        "target": "readmission_30d",
        "model_type": "invalid_model",
        "features": {},
    })
    assert r.status_code == 422


def test_predict_empty_features(client, sample_request):
    """Empty features dict — all features imputed."""
    req = dict(sample_request)
    req["features"] = {}
    r = client.post("/predict", json=req)
    assert r.status_code == 200


def test_predict_extra_features_ignored(client, sample_request):
    """Extra features not in the model schema are silently ignored."""
    req = dict(sample_request)
    req["features"]["nonexistent_feature"] = 999.0
    r = client.post("/predict", json=req)
    assert r.status_code == 200
