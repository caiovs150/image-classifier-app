FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf-cache \
    PRELOAD_MODEL=1

WORKDIR /srv

# CPU-версия PyTorch (намного меньше CUDA-сборки), затем остальные зависимости API.
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-api.txt -r requirements.txt

# Веса модели скачиваются при сборке образа, чтобы контейнер быстро стартовал.
RUN python -c "from transformers import pipeline; pipeline('image-classification', model='microsoft/resnet-50')"

COPY app ./app
COPY streamlit_app.py ./

EXPOSE 8000
# PORT задаёт Render; локально по умолчанию 8000.
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
