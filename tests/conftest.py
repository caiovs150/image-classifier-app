"""Общие фикстуры. Реальная модель в тестах не загружается — используется заглушка."""

import io

import pytest
from PIL import Image

from app.classifier import ImageClassifier

# Намеренно в неотсортированном порядке — проверяем, что обёртка сортирует результат.
FAKE_OUTPUT = [
    {"label": "dog", "score": 0.30},
    {"label": "cat", "score": 0.60},
    {"label": "fox", "score": 0.10},
]


def make_image_bytes(fmt: str = "PNG", size=(64, 48), color=(200, 30, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def png_bytes() -> bytes:
    return make_image_bytes("PNG")


@pytest.fixture
def jpeg_bytes() -> bytes:
    return make_image_bytes("JPEG")


@pytest.fixture
def factory_calls():
    """Список вызовов фабрики — позволяет проверить ленивую загрузку."""
    return []


@pytest.fixture
def fake_classifier(factory_calls) -> ImageClassifier:
    def factory(model_id):
        factory_calls.append(model_id)

        def pipe(image, top_k=5):
            return FAKE_OUTPUT[:top_k]

        return pipe

    return ImageClassifier(model_id="fake/model", pipeline_factory=factory)
