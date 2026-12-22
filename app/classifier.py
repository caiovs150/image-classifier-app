"""Обёртка над предобученной моделью классификации изображений.

Модель по умолчанию — ``microsoft/resnet-50`` (Hugging Face Hub, обучена на ImageNet-1k).
Тяжёлые зависимости (``transformers``, ``torch``) импортируются лениво — только при
первом обращении к модели. Благодаря этому тесты и CI работают без загрузки модели:
в них вместо реальной модели подставляется «фабрика»-заглушка.
"""

from __future__ import annotations

import io
import os
import threading
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

from PIL import Image, UnidentifiedImageError

MODEL_ID: str = os.getenv("MODEL_ID", "microsoft/resnet-50")
MAX_IMAGE_BYTES: int = int(os.getenv("MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))  # 10 МБ
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
MAX_TOP_K = 10


class InvalidImageError(ValueError):
    """Файл не является корректным изображением поддерживаемого формата."""


class ImageTooLargeError(InvalidImageError):
    """Размер файла превышает допустимый."""


@dataclass(frozen=True)
class Prediction:
    """Один результат классификации: метка класса и вероятность."""

    label: str
    score: float


def load_image(data: bytes) -> Image.Image:
    """Проверяет байты и возвращает изображение в режиме RGB.

    Raises:
        InvalidImageError: пустой файл, не изображение или неподдерживаемый формат.
        ImageTooLargeError: файл больше ``MAX_IMAGE_BYTES``.
    """
    if not data:
        raise InvalidImageError("Файл пустой.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageTooLargeError(
            f"Файл больше допустимого размера ({MAX_IMAGE_BYTES // (1024 * 1024)} МБ)."
        )
    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()  # проверка целостности; после verify объект непригоден
        image = Image.open(io.BytesIO(data))
        fmt = image.format
        if fmt not in ALLOWED_FORMATS:
            raise InvalidImageError(
                f"Формат {fmt!r} не поддерживается. Допустимы: {', '.join(sorted(ALLOWED_FORMATS))}."
            )
        return image.convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("Файл не является корректным изображением.") from exc


def _default_pipeline_factory(model_id: str) -> Callable[..., Any]:
    """Создаёт настоящий конвейер Hugging Face (скачивает веса при первом запуске)."""
    from transformers import pipeline  # ленивый импорт

    return pipeline("image-classification", model=model_id)


class ImageClassifier:
    """Классификатор изображений с ленивой загрузкой модели.

    Args:
        model_id: идентификатор модели на Hugging Face Hub.
        pipeline_factory: функция ``model_id -> callable``; нужна для подмены в тестах.
    """

    def __init__(
        self,
        model_id: str = MODEL_ID,
        pipeline_factory: Optional[Callable[[str], Callable[..., Any]]] = None,
    ) -> None:
        self.model_id = model_id
        self._factory = pipeline_factory or _default_pipeline_factory
        self._pipe: Optional[Callable[..., Any]] = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._pipe is not None

    def _get_pipe(self) -> Callable[..., Any]:
        if self._pipe is None:
            with self._lock:
                if self._pipe is None:
                    self._pipe = self._factory(self.model_id)
        return self._pipe

    def predict(self, image: Image.Image, top_k: int = 5) -> List[Prediction]:
        """Возвращает ``top_k`` наиболее вероятных классов по убыванию вероятности."""
        if not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k должен быть в диапазоне 1..{MAX_TOP_K}.")
        raw = self._get_pipe()(image, top_k=top_k)
        result = [Prediction(label=str(r["label"]), score=float(r["score"])) for r in raw]
        result.sort(key=lambda p: p.score, reverse=True)
        return result[:top_k]
