# 🖼️ Image Classifier — Web + API для классификации изображений

[![CI/CD](https://github.com/<ВАШ_ЛОГИН>/image-classifier-app/actions/workflows/ci.yml/badge.svg)](https://github.com/<ВАШ_ЛОГИН>/image-classifier-app/actions/workflows/ci.yml)

Проект по дисциплине «Проектный практикум» (КГЭУ, ИИНм-2-26). Предобученная модель
**[microsoft/resnet-50](https://huggingface.co/microsoft/resnet-50)** (Hugging Face, ImageNet-1k, 1000 классов)
развёрнута как REST API на **FastAPI** и снабжена Web-интерфейсом на **Streamlit**.
Обучение собственной модели не выполнялось — используется готовая.

```
┌──────────────┐  HTTP multipart   ┌───────────────────────────┐   ┌──────────────────┐
│  Браузер /   │ ────────────────► │  FastAPI  (app/api.py)    │──►│ ImageClassifier  │
│  Postman /   │ ◄──────────────── │  /health  /predict  /docs │   │ (app/classifier) │
│  curl        │       JSON        └───────────────────────────┘   │ transformers +   │
└──────┬───────┘                              ▲                    │ ResNet-50        │
       │                                      │ HTTP               └──────────────────┘
       ▼                          ┌───────────┴──────────┐
 Streamlit UI ───────────────────►│ app/client.py        │
 (streamlit_app.py)               └──────────────────────┘
```

## Структура репозитория

| Путь | Назначение |
|---|---|
| `app/classifier.py` | загрузка/валидация изображения, обёртка над моделью (ленивая загрузка) |
| `app/api.py` | FastAPI: `GET /health`, `POST /predict` |
| `app/schemas.py` | Pydantic-схемы ответов |
| `app/client.py` | HTTP-клиент к API для Streamlit |
| `streamlit_app.py` | Web-интерфейс |
| `tests/` | тесты pytest (модель подменяется заглушкой) |
| `notebooks/demo_colab.ipynb` | демонстрация модели в Google Colab |
| `.github/workflows/ci.yml` | CI (тесты на push/PR) + CD (деплой после успешных тестов) |
| `Dockerfile`, `docker-compose.yml` | контейнеризация |

## Быстрый старт

```bash
git clone https://github.com/<caiovs150>/image-classifier-app.git
cd image-classifier-app
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements-api.txt -r requirements.txt
uvicorn app.api:app --port 8000                         # терминал 1: API  → http://localhost:8000/docs
streamlit run streamlit_app.py                          # терминал 2: Web  → http://localhost:8501
```

При первом запросе `transformers` скачает веса модели (~100 МБ). Чтобы загрузить модель при старте,
задайте `PRELOAD_MODEL=1`. Другую модель классификации можно выбрать переменной `MODEL_ID`.

### Через Docker

```bash
docker compose up --build
# API: http://localhost:8000/docs   Web: http://localhost:8501
```

## API

| Метод | Путь | Описание |
|---|---|---|
| GET | `/health` | статус сервиса, имя модели, загружена ли она |
| POST | `/predict?top_k=5` | `multipart/form-data`, поле `file` — изображение (JPEG/PNG/WEBP/BMP, ≤ 10 МБ) |

```bash
curl -X POST "http://localhost:8000/predict?top_k=3" -F "file=@cat.jpg"
```

```json
{
  "model": "microsoft/resnet-50",
  "filename": "cat.jpg",
  "predictions": [
    {"label": "tabby, tabby cat", "score": 0.71},
    {"label": "tiger cat", "score": 0.19},
    {"label": "Egyptian cat", "score": 0.06}
  ],
  "inference_ms": 85.3
}
```
*(числа в примере иллюстративные)*

Коды ошибок: `400` — не изображение/неподдерживаемый формат, `413` — файл слишком большой,
`422` — неверные параметры (например, `top_k` вне 1..10), `500` — ошибка инференса.

## Тесты

```bash
pip install -r requirements-dev.txt
pytest --cov=app
```

Тесты не скачивают модель: в них вместо `transformers.pipeline` подставляется заглушка
(`pipeline_factory`), поэтому CI выполняется за секунды. Проверяются валидация изображений,
ленивая загрузка и сортировка результатов, все эндпоинты и коды ошибок API, HTTP-клиент.

## CI/CD (GitHub Actions)

`.github/workflows/ci.yml`:

1. **test** — на каждый `push` в любую ветку и на `pull_request` в `main`: установка зависимостей и
   `pytest` на Python 3.10 / 3.11 / 3.12.
2. **deploy** — только при `push` в `main` и **только если все тесты прошли** (`needs: test`):
   вызывает Deploy Hook облачной платформы Render.

### Настройка развёртывания

**API (Render):**
1. На [render.com](https://render.com) → *New → Web Service* → подключить репозиторий, *Runtime: Docker*.
2. В настройках сервиса отключить *Auto-Deploy* (деплой запускает GitHub Actions).
3. *Settings → Deploy Hook* → скопировать URL.
4. В GitHub: *Settings → Secrets and variables → Actions → New repository secret* —
   имя `RENDER_DEPLOY_HOOK_URL`, значение — URL хука.

> Бесплатный тариф Render ограничен по памяти (512 МБ); если PyTorch + ResNet-50 не помещаются,
> выберите платный тариф или разверните тот же Docker-образ в Hugging Face Spaces.

**Web (Streamlit Community Cloud):**
1. [share.streamlit.io](https://share.streamlit.io) → *New app* → репозиторий, ветка `main`, файл `streamlit_app.py`.
2. *Advanced settings → Secrets*: `API_URL = "https://<ваш-сервис>.onrender.com"`.
   (Streamlit Cloud сам пересобирает приложение при каждом push.)

## Командная работа

* Ветки: `main` (стабильная, защищена) ← `feature/*`. Прямые push в `main` запрещены, изменения — через Pull Request.
* Каждый PR проходит CI и code review участником команды; шаблон PR — `.github/pull_request_template.md`.
* Задачи ведутся в GitHub Issues, PR ссылаются на них (`Closes #N`).
* Сообщения коммитов — в повелительном наклонении («Добавить эндпоинт /health»).

## Лицензия и источники

Модель: He K. et al., *Deep Residual Learning for Image Recognition*, CVPR 2016; веса — `microsoft/resnet-50` на Hugging Face.
