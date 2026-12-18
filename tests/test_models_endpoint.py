"""Tests for GET /models."""


def test_list_models(client):
    r = client.get("/models")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] >= 1
    assert len(body["models"]) == body["total"]

    model = body["models"][0]
    assert "target" in model
    assert "model_type" in model
    assert "anonymisation_level" in model
    assert "feature_count" in model
