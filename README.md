# Telco Customer Churn Prediction

End-to-end machine learning project for predicting telecom customer churn using PyTorch.

## Business problem

Customer churn is a major challenge for telecom companies. Retaining an existing customer is usually more cost-effective than acquiring a new one.

This project builds a machine learning system that estimates the probability that a customer will churn. It helps a retention team identify high-risk customers and prioritize retention offers.

## Project workflow

- Exploratory data analysis
- Data cleaning and preprocessing
- Feature engineering
- Baseline model training
- Neural network training with PyTorch
- Classification threshold optimization
- Model evaluation on a held-out test set
- Interactive Streamlit demo

## Tech stack

- Python
- PyTorch
- pandas
- NumPy
- scikit-learn
- matplotlib
- seaborn
- Streamlit
- Git / GitHub

## Results

On the test set, using the optimized classification threshold of 0.29:

| Metric | Value |
|---|---:|
| Precision | 0.5180 |
| Recall | 0.8852 |
| F1-score | 0.6536 |
| ROC-AUC | To be added |

The classification threshold was selected on the validation set to maximize F1-score. The model prioritizes recall, helping identify most customers at risk of churn for retention campaigns.

## Streamlit demo

The application allows users to enter customer details and receive an estimated churn probability.

![Streamlit demo](docs/streamlit_demo.png)

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

PYTHONPATH=src python src/train_pytorch.py
PYTHONPATH=src python src/tune_threshold.py

streamlit run app/streamlit_app.py
```

## Project structure

```text
src/       Data preparation, feature engineering, models, training, and evaluation
app/       Streamlit demo
models/    Trained model artifacts
data/      Raw and processed datasets
reports/   Charts and analysis outputs
docs/      Project screenshots and documentation
```