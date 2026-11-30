import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

from model import ChurnClassifier

MODELS_PATH = "models"

st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon="📊",
    layout="centered",
)

st.title("📊 Прогноз оттока клиента")
st.write(
    "Введите параметры клиента, чтобы оценить вероятность его ухода."
)

@st.cache_resource
def load_artifacts():
    artifacts = joblib.load(f"{MODELS_PATH}/pytorch_preprocessor.joblib")

    preprocessor = artifacts["preprocessor"]
    input_dim = artifacts["input_dim"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ChurnClassifier(input_dim=input_dim).to(device)

    state_dict = torch.load(
        f"{MODELS_PATH}/best_churn_model.pt",
        map_location=device,
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model, preprocessor, device


model, preprocessor, device = load_artifacts()

gender = st.selectbox("Пол", ["Female", "Male"])
senior_citizen = st.selectbox("Пенсионный возраст", ["Нет", "Да"])
partner = st.selectbox("Есть партнёр", ["Нет", "Да"])
dependents = st.selectbox("Есть иждивенцы", ["Нет", "Да"])

tenure = st.slider(
    "Стаж клиента, месяцев",
    min_value=0,
    max_value=72,
    value=12,
)

phone_service = st.selectbox("Телефонная связь", ["Нет", "Да"])
multiple_lines = st.selectbox(
    "Несколько телефонных линий",
    ["No", "Yes", "No phone service"],
)

internet_service = st.selectbox(
    "Тип интернета",
    ["DSL", "Fiber optic", "No"],
)

online_security = st.selectbox(
    "Online Security",
    ["No", "Yes", "No internet service"],
)

online_backup = st.selectbox(
    "Online Backup",
    ["No", "Yes", "No internet service"],
)

device_protection = st.selectbox(
    "Device Protection",
    ["No", "Yes", "No internet service"],
)

tech_support = st.selectbox(
    "Tech Support",
    ["No", "Yes", "No internet service"],
)

streaming_tv = st.selectbox(
    "Streaming TV",
    ["No", "Yes", "No internet service"],
)

streaming_movies = st.selectbox(
    "Streaming Movies",
    ["No", "Yes", "No internet service"],
)

contract = st.selectbox(
    "Тип контракта",
    ["Month-to-month", "One year", "Two year"],
)

paperless_billing = st.selectbox(
    "Электронные счета",
    ["Нет", "Да"],
)

payment_method = st.selectbox(
    "Способ оплаты",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
)

monthly_charges = st.number_input(
    "Ежемесячный платёж",
    min_value=0.0,
    value=70.0,
)

total_charges = st.number_input(
    "Общая сумма платежей",
    min_value=0.0,
    value=1000.0,
)

if st.button("Рассчитать вероятность оттока"):
    input_data = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_citizen == "Да" else 0,
        "Partner": "Yes" if partner == "Да" else "No",
        "Dependents": "Yes" if dependents == "Да" else "No",
        "tenure": tenure,
        "PhoneService": "Yes" if phone_service == "Да" else "No",
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": "Yes" if paperless_billing == "Да" else "No",
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    input_df = pd.DataFrame([input_data])

    try:
        features = preprocessor.transform(input_df)
        features_tensor = torch.tensor(
            features,
            dtype=torch.float32,
        ).to(device)

        with torch.no_grad():
            logits = model(features_tensor)
            probability = torch.sigmoid(logits).cpu().numpy().flatten()[0]

        st.subheader("Результат")

        st.metric(
            label="Вероятность оттока",
            value=f"{probability:.1%}",
        )

        if probability >= 0.5:
            st.error(
                "Высокий риск оттока. "
                "Рекомендуется предложить персональные условия, "
                "техподдержку или альтернативный тариф."
            )
        else:
            st.success(
                "Низкий риск оттока. "
                "Клиента можно включить в стандартную программу удержания."
            )

        st.progress(float(probability))

    except Exception as error:
        st.error(f"Ошибка при обработке данных: {error}")