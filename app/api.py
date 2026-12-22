"""REST API на FastAPI.

Запуск:  uvicorn app.api:app --host 0.0.0.0 --port 8000
Документация (Swagger UI): http://localhost:8000/docs
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from app import __version__
from app.classifier import (
    ImageClassifier,
    ImageTooLargeError,
    InvalidImageError,
    MAX_TOP_K,
    load_image,
)
from app.schemas import HealthResponse, PredictionItem, PredictionResponse


@lru_cache(maxsize=1)
def get_classifier() -> ImageClassifier:
    """Единственный экземпляр классификатора на процесс (зависимость FastAPI)."""
    return ImageClassifier()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # PRELOAD_MODEL=1 — загрузить модель при старте, а не при первом запросе.
    if os.getenv("PRELOAD_MODEL") == "1":
        await run_in_threadpool(get_classifier()._get_pipe)
    yield


app = FastAPI(
    title="Image Classifier API",
    description="Классификация изображений предобученной моделью ResNet-50 (ImageNet-1k).",
    version=__version__,
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health(clf: ImageClassifier = Depends(get_classifier)) -> HealthResponse:
    """Проверка работоспособности сервиса."""
    return HealthResponse(status="ok", model=clf.model_id, loaded=clf.loaded)


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(
    file: UploadFile = File(..., description="Изображение JPEG/PNG/WEBP/BMP"),
    top_k: int = Query(5, ge=1, le=MAX_TOP_K, description="Сколько лучших классов вернуть"),
    clf: ImageClassifier = Depends(get_classifier),
) -> PredictionResponse:
    """Классифицирует загруженное изображение и возвращает top-k классов."""
    data = await file.read()
    try:
        image = load_image(data)
    except ImageTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    started = time.perf_counter()
    try:
        predictions = await run_in_threadpool(clf.predict, image, top_k)
    except Exception as exc:  # ошибка модели не должна ронять сервис
        raise HTTPException(status_code=500, detail="Ошибка при выполнении инференса.") from exc
    elapsed_ms = (time.perf_counter() - started) * 1000

    return PredictionResponse(
        model=clf.model_id,
        filename=file.filename,
        predictions=[PredictionItem(label=p.label, score=p.score) for p in predictions],
        inference_ms=round(elapsed_ms, 2),
    )
