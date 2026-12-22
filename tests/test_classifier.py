import pytest
from PIL import Image

import app.classifier as clf_module
from app.classifier import (
    ImageClassifier,
    ImageTooLargeError,
    InvalidImageError,
    load_image,
)
from tests.conftest import make_image_bytes


# ---------- load_image ----------

def test_load_image_png_returns_rgb(png_bytes):
    image = load_image(png_bytes)
    assert isinstance(image, Image.Image)
    assert image.mode == "RGB"
    assert image.size == (64, 48)


def test_load_image_jpeg_ok(jpeg_bytes):
    assert load_image(jpeg_bytes).mode == "RGB"


def test_load_image_empty_raises():
    with pytest.raises(InvalidImageError):
        load_image(b"")


def test_load_image_garbage_raises():
    with pytest.raises(InvalidImageError):
        load_image(b"this is definitely not an image")


def test_load_image_truncated_raises(png_bytes):
    with pytest.raises(InvalidImageError):
        load_image(png_bytes[:20])


def test_load_image_unsupported_format_raises():
    gif = make_image_bytes("GIF")
    with pytest.raises(InvalidImageError, match="не поддерживается"):
        load_image(gif)


def test_load_image_too_large_raises(monkeypatch, png_bytes):
    monkeypatch.setattr(clf_module, "MAX_IMAGE_BYTES", 10)
    with pytest.raises(ImageTooLargeError):
        load_image(png_bytes)


def test_too_large_is_subclass_of_invalid():
    assert issubclass(ImageTooLargeError, InvalidImageError)


# ---------- ImageClassifier ----------

def test_model_is_loaded_lazily(fake_classifier, factory_calls, png_bytes):
    assert not fake_classifier.loaded
    assert factory_calls == []
    fake_classifier.predict(load_image(png_bytes))
    assert fake_classifier.loaded
    assert factory_calls == ["fake/model"]


def test_model_is_loaded_only_once(fake_classifier, factory_calls, png_bytes):
    image = load_image(png_bytes)
    fake_classifier.predict(image)
    fake_classifier.predict(image)
    assert len(factory_calls) == 1


def test_predict_sorts_by_score_desc(fake_classifier, png_bytes):
    result = fake_classifier.predict(load_image(png_bytes), top_k=3)
    assert [p.label for p in result] == ["cat", "dog", "fox"]
    assert [p.score for p in result] == sorted((p.score for p in result), reverse=True)


def test_predict_respects_top_k(fake_classifier, png_bytes):
    result = fake_classifier.predict(load_image(png_bytes), top_k=2)
    assert len(result) == 2


@pytest.mark.parametrize("bad_top_k", [0, -1, 11, 100])
def test_predict_rejects_bad_top_k(fake_classifier, png_bytes, bad_top_k):
    with pytest.raises(ValueError):
        fake_classifier.predict(load_image(png_bytes), top_k=bad_top_k)


def test_scores_are_floats_and_labels_strings(fake_classifier, png_bytes):
    for p in fake_classifier.predict(load_image(png_bytes)):
        assert isinstance(p.label, str)
        assert isinstance(p.score, float)
