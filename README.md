# 🏦 Credit Risk Scoring Model

Пет-проект для оценки вероятности дефолта заемщика на основе алгоритмов машинного обучения (LightGBM). Проект включает в себя пайплайн обработки данных, REST API на базе FastAPI и пользовательский веб-интерфейс на Streamlit.

## 📁 Структура проекта
* `preprocessing.py` — модуль очистки и подготовки данных (обработка пропусков, выбросов, One-Hot Encoding).
* `model_train.py` — скрипт обучения модели LightGBM и сохранения артефактов (`lgbm_model.pkl` и `model_columns.pkl`).
* `api.py` — микросервис Backend (FastAPI), предоставляющий эндпоинт `/predict`.
* `app.py` — пользовательский интерфейс Frontend (Streamlit).
* `credit_risk_dataset.csv` — исходные данные.

## 🚀 Как запустить локально

**1. Клонируйте репозиторий и установите зависимости:**
```bash
pip install -r requirements.txt