"""HTTP-клиент к API. Используется Streamlit-интерфейсом (и тестируется отдельно)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import requests


class ApiError(RuntimeError):
    """Ошибка обращения к API (сервис недоступен или вернул ошибку)."""


def _detail(response: requests.Response) -> str:
    try:
        return str(response.json().get("detail", response.text))
    except ValueError:
        return response.text


def predict_via_api(
    api_url: str,
    content: bytes,
    filename: str,
    content_type: Optional[str] = None,
    top_k: int = 5,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """Отправляет изображение в ``POST /predict`` и возвращает разобранный JSON."""
    try:
        response = requests.post(
            f"{api_url.rstrip('/')}/predict",
            files={"file": (filename, content, content_type or "application/octet-stream")},
            params={"top_k": top_k},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise ApiError(f"API недоступен: {exc}") from exc
    if response.status_code != 200:
        raise ApiError(f"Ошибка API {response.status_code}: {_detail(response)}")
    return response.json()


def check_health(api_url: str, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    """Возвращает ответ ``GET /health`` или ``None``, если сервис недоступен."""
    try:
        response = requests.get(f"{api_url.rstrip('/')}/health", timeout=timeout)
        return response.json() if response.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None
