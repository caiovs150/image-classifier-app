import pytest
import requests

import app.client as client_module
from app.client import ApiError, check_health, predict_via_api


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def test_predict_via_api_success(monkeypatch):
    captured = {}

    def fake_post(url, files, params, timeout):
        captured.update(url=url, files=files, params=params)
        return FakeResponse(200, {"predictions": [{"label": "cat", "score": 0.9}]})

    monkeypatch.setattr(client_module.requests, "post", fake_post)
    result = predict_via_api("http://api:8000/", b"bytes", "a.png", "image/png", top_k=3)
    assert result["predictions"][0]["label"] == "cat"
    assert captured["url"] == "http://api:8000/predict"  # лишний "/" убран
    assert captured["params"] == {"top_k": 3}
    assert captured["files"]["file"][0] == "a.png"


def test_predict_via_api_http_error_includes_detail(monkeypatch):
    monkeypatch.setattr(
        client_module.requests,
        "post",
        lambda *a, **k: FakeResponse(400, {"detail": "Файл пустой."}),
    )
    with pytest.raises(ApiError, match="400.*Файл пустой"):
        predict_via_api("http://x", b"", "a.png")


def test_predict_via_api_non_json_error_uses_text(monkeypatch):
    monkeypatch.setattr(
        client_module.requests, "post", lambda *a, **k: FakeResponse(502, None, "Bad gateway")
    )
    with pytest.raises(ApiError, match="Bad gateway"):
        predict_via_api("http://x", b"1", "a.png")


def test_predict_via_api_connection_error(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(client_module.requests, "post", boom)
    with pytest.raises(ApiError, match="недоступен"):
        predict_via_api("http://x", b"1", "a.png")


def test_check_health_ok(monkeypatch):
    monkeypatch.setattr(
        client_module.requests, "get", lambda *a, **k: FakeResponse(200, {"status": "ok"})
    )
    assert check_health("http://x") == {"status": "ok"}


def test_check_health_unavailable(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(client_module.requests, "get", boom)
    assert check_health("http://x") is None


def test_check_health_bad_status(monkeypatch):
    monkeypatch.setattr(client_module.requests, "get", lambda *a, **k: FakeResponse(503, {}))
    assert check_health("http://x") is None
