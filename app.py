import streamlit as st
import requests

# URL FastAPI сервиса
API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Credit Risk UI", layout="centered")

st.title("Калькулятор кредитного риска")
st.write("Заполните анкету для оценки вероятности одобрения.")

with st.form("credit_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Возраст", min_value=18, max_value=100, value=25)
        income = st.number_input("Годовой доход ($)", min_value=0, value=50000)
        emp_length = st.number_input("Стаж работы (лет)", min_value=0, max_value=60, value=5)
        home_ownership = st.selectbox("Жилье", ["RENT", "OWN", "MORTGAGE", "OTHER"])

    with col2:
        loan_amount = st.number_input("Сумма кредита ($)", min_value=0, value=10000)
        loan_intent = st.selectbox("Цель", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT",
                                            "DEBTCONSOLIDATION"])
        loan_grade = st.selectbox("Кредитный рейтинг (Grade)", ["A", "B", "C", "D", "E", "F", "G"])
        cred_hist_length = st.number_input("Срок кред. истории (лет)", min_value=0, max_value=50, value=2)

    default_history = st.selectbox("Были ли дефолты ранее?", ["No", "Yes"])

    submit = st.form_submit_button("Отправить заявку")

if submit:
    # Формируем payload для отправки на API
    payload = {
        "person_age": age,
        "person_income": income,
        "person_emp_length": emp_length,
        "loan_amnt": loan_amount,
        "loan_int_rate": 11.0,
        "cb_person_cred_hist_length": cred_hist_length,
        "cb_person_default_on_file": 1 if default_history == "Yes" else 0,
        "person_home_ownership": home_ownership,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade
    }

    # Отправляем POST-запрос к FastAPI
    try:
        response = requests.post(API_URL, json=payload)
        response.raise_for_status()
        result = response.json()

        probability = result["risk_probability"]
        risk_percent = round(probability * 100, 2)

        st.divider()
        if result["is_default"] == 0:
            st.success(f"✅ Кредит одобрен! Вероятность дефолта: {risk_percent}%")
        else:
            st.error(f"❌ В кредите отказано. Высокий риск дефолта: {risk_percent}%")

        st.progress(probability)

    except requests.exceptions.ConnectionError:
        st.error("Ошибка подключения к API. Убедитесь, что FastAPI сервер запущен на порту 8000.")