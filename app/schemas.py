"""Pydantic-схемы ответов API."""

from typing import List, Optional

from pydantic import BaseModel, Field


class PredictionItem(BaseModel):
    label: str = Field(description="Название класса (ImageNet-1k)")
    score: float = Field(ge=0.0, le=1.0, description="Вероятность класса")


class PredictionResponse(BaseModel):
    model: str = Field(description="Идентификатор модели")
    filename: Optional[str] = Field(default=None, description="Имя загруженного файла")
    predictions: List[PredictionItem]
    inference_ms: float = Field(description="Время инференса, мс")


class HealthResponse(BaseModel):
    status: str
    model: str
    loaded: bool = Field(description="Загружена ли модель в память")
