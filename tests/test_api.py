import pytest
from fastapi.testclient import TestClient

import app.classifier as clf_module
from app.api import app, get_classifier
from app.classifier import ImageClassifier


@pytest.fixture
def client(fake_classifier):
    app.dependency_overrides[get_classifier] = lambda: fake_classifier
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _post(client, content, name="img.png", ctype="image/png", **params):
    return client.post("/predict", files={"file": (name, content, ctype)}, params=params)


def test_health_before_prediction(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "fake/model", "loaded": False}


def test_predict_returns_sorted_top_k(client, png_bytes):
    response = _post(client, png_bytes, top_k=2)
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "fake/model"
    assert body["filename"] == "img.png"
    assert [p["label"] for p in body["predictions"]] == ["cat", "dog"]
    assert body["inference_ms"] >= 0


def test_predict_default_top_k_is_5_but_limited_by_model(client, png_bytes):
    response = _post(client, png_bytes)
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 3  # заглушка возвращает 3 класса


def test_health_after_prediction_shows_loaded(client, png_bytes):
    _post(client, png_bytes)
    assert client.get("/health").json()["loaded"] is True


def test_predict_accepts_jpeg(client, jpeg_bytes):
    assert _post(client, jpeg_bytes, "photo.jpg", "image/jpeg").status_code == 200


def test_predict_rejects_non_image(client):
    response = _post(client, b"not an image", "a.txt", "text/plain")
    assert response.status_code == 400
    assert "изображением" in response.json()["detail"]


def test_predict_rejects_empty_file(client):
    assert _post(client, b"").status_code == 400


def test_predict_too_large_returns_413(client, png_bytes, monkeypatch):
    monkeypatch.setattr(clf_module, "MAX_IMAGE_BYTES", 10)
    assert _post(client, png_bytes).status_code == 413


@pytest.mark.parametrize("top_k", [0, 11, -3])
def test_predict_validates_top_k(client, png_bytes, top_k):
    assert _post(client, png_bytes, top_k=top_k).status_code == 422


def test_predict_requires_file(client):
    assert client.post("/predict").status_code == 422


def test_model_failure_returns_500_json(png_bytes):
    def broken_factory(model_id):
        def pipe(image, top_k=5):
            raise RuntimeError("boom")

        return pipe

    broken = ImageClassifier(model_id="broken", pipeline_factory=broken_factory)
    app.dependency_overrides[get_classifier] = lambda: broken
    try:
        with TestClient(app) as test_client:
            response = _post(test_client, png_bytes)
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 500
    assert "инференса" in response.json()["detail"]


def test_openapi_schema_exposes_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/predict" in paths and "/health" in paths
