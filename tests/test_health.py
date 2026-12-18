"""Tests for /healthz and /readyz endpoints."""


def test_healthz_returns_200(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body
    assert "uptime_seconds" in body


def test_readyz_returns_200_when_artifacts_exist(client):
    r = client.get("/readyz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready"
    assert body["models_available"] >= 1
