from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title="Credit Risk API", description="API для предсказания вероятности дефолта по кредиту")

try:
    model = joblib.load('lgbm_model.pkl')
    model_columns = joblib.load('model_columns.pkl')
except FileNotFoundError:
    print("Ошибка: Модель не найдена. Сначала запустите model_train.py")


class ClientData(BaseModel):
    person_age: int
    person_income: float
    person_emp_length: float
    loan_amnt: float
    loan_int_rate: float
    cb_person_cred_hist_length: int
    cb_person_default_on_file: int
    person_home_ownership: str
    loan_intent: str
    loan_grade: str


@app.post("/predict")
def predict_risk(data: ClientData):
    try:
        # 1. Конвертируем входные данные в словарь
        input_dict = data.dict()

        # Вычисляем производный признак
        input_dict['loan_percent_income'] = round(data.loan_amnt / data.person_income,
                                                  2) if data.person_income > 0 else 0

        # 2. Переводим в DataFrame и применяем OHE
        df_input = pd.DataFrame([input_dict])
        df_encoded = pd.get_dummies(df_input)

        # 3. Выравниваем колонки с теми, что были при обучении
        final_df = pd.DataFrame(0, index=[0], columns=model_columns)
        for col in df_encoded.columns:
            if col in final_df.columns:
                final_df[col] = df_encoded[col]

        # 4. Предсказание
        probability = float(model.predict_proba(final_df)[0][1])
        prediction = int(model.predict(final_df)[0])

        # 5. Возвращаем JSON
        return {
            "risk_probability": round(probability, 4),
            "is_default": prediction,
            "status": "Rejected" if prediction == 1 else "Approved"
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))