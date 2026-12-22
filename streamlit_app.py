"""Web-интерфейс на Streamlit. Запуск:  streamlit run streamlit_app.py

Интерфейс не содержит модели: он отправляет изображение в FastAPI-сервис
(адрес берётся из переменной окружения API_URL или вводится в боковой панели).
"""

import os

import streamlit as st

from app.client import ApiError, check_health, predict_via_api

DEFAULT_API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Классификатор изображений", page_icon="🖼️", layout="centered")
st.title("🖼️ Классификатор изображений")
st.caption("Предобученная модель ResNet-50 (ImageNet-1k, 1000 классов) · Streamlit + FastAPI")

with st.sidebar:
    st.header("Настройки")
    api_url = st.text_input("Адрес API", value=DEFAULT_API_URL)
    top_k = st.slider("Сколько классов показать", min_value=1, max_value=10, value=5)
    health = check_health(api_url)
    if health:
        st.success(f"API доступен · модель: {health['model']}")
    else:
        st.error("API недоступен. Проверьте адрес и запущен ли сервис.")

uploaded = st.file_uploader("Загрузите изображение", type=["jpg", "jpeg", "png", "webp", "bmp"])

if uploaded is not None:
    st.image(uploaded, caption=uploaded.name, use_container_width=True)
    if st.button("Классифицировать", type="primary"):
        with st.spinner("Модель анализирует изображение…"):
            try:
                result = predict_via_api(
                    api_url,
                    uploaded.getvalue(),
                    uploaded.name,
                    uploaded.type,
                    top_k=top_k,
                )
            except ApiError as exc:
                st.error(str(exc))
            else:
                st.subheader("Результат")
                for item in result["predictions"]:
                    st.write(f"**{item['label']}** — {item['score']:.1%}")
                    st.progress(min(max(item["score"], 0.0), 1.0))
                st.caption(f"Время инференса: {result['inference_ms']:.0f} мс")
else:
    st.info("Загрузите файл JPEG, PNG, WEBP или BMP, чтобы получить предсказание.")
