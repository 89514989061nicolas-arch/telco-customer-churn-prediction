# Telco Customer Churn Prediction

End-to-end ML-проект для прогнозирования вероятности оттока клиентов телеком-компании.

## Бизнес-задача

Определить клиентов с высоким риском ухода, чтобы retention-команда могла приоритетно работать с наиболее уязвимой аудиторией.

## Решение

- Проведён исследовательский анализ данных (EDA)
- Созданы дополнительные признаки: средний платёж, стаж в годах, число подключённых сервисов, флаг нового клиента
- Обучена baseline-модель Logistic Regression
- Обучена нейросеть на PyTorch
- Подобран оптимальный порог классификации на validation-выборке
- Создано интерактивное Streamlit-демо

## Стек

Python, PyTorch, pandas, NumPy, scikit-learn, matplotlib, seaborn, Streamlit, Git/GitHub.

## Результаты

- ROC-AUC: [вставь значение]
- Recall для класса Churn: [вставь значение]
- Precision для класса Churn: [вставь значение]
- F1-score: [вставь значение]

## Как запустить

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

PYTHONPATH=src python src/data_prep.py
PYTHONPATH=src python src/train_baseline.py
PYTHONPATH=src python src/train_pytorch.py
PYTHONPATH=src python src/tune_threshold.py

streamlit run app/streamlit_app.py
```

## Структура проекта

```text
src/           — подготовка данных, модели, обучение и оценка
data/          — исходные и обработанные данные
models/        — обученные модели и препроцессоры
reports/       — графики и результаты анализа
app/           — Streamlit-демо
notebooks/     — исследовательские ноутбуки
```

## Results

On the test set, using the optimized classification threshold of 0.29:

| Metric | Value |
|---|---:|
| Precision | 0.5180 |
| Recall | 0.8852 |
| F1-score | 0.6536 |
| ROC-AUC | To be added |

The threshold was selected on the validation set to maximize F1-score. The model prioritizes recall, helping identify most customers at risk of churn for retention campaigns.

## Streamlit demo

The application allows users to enter customer details and receive an estimated churn probability.

![Streamlit demo](docs/streamlit_demo.png)