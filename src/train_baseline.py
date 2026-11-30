from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)

from config import (
    FIGURES_PATH,
    MODELS_PATH,
    RANDOM_STATE,
)
from features import prepare_features, load_clean_data
from config import PROCESSED_DATA_PATH


def evaluate_model(model, X, y, dataset_name: str) -> dict:
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_proba),
    }

    print(f"\nМетрики на {dataset_name}:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification report:")
    print(classification_report(y, y_pred, target_names=["No churn", "Churn"]))

    return metrics


def plot_confusion_matrix(model, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        display_labels=["No churn", "Churn"],
        cmap="Blues",
        ax=ax,
    )
    plt.title("Confusion matrix — Logistic Regression")
    plt.tight_layout()
    plt.savefig(FIGURES_PATH / "baseline_confusion_matrix.png", dpi=300)
    plt.show()


def plot_roc_curve(model, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test,
        name="Logistic Regression",
        ax=ax,
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title("ROC-кривая — Logistic Regression")
    plt.tight_layout()
    plt.savefig(FIGURES_PATH / "baseline_roc_curve.png", dpi=300)
    plt.show()


def train_baseline():
    df = load_clean_data(PROCESSED_DATA_PATH)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        preprocessor,
        numeric_features,
        categorical_features,
    ) = prepare_features(df)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    model.fit(X_train_processed, y_train)

    evaluate_model(model, X_train_processed, y_train, "train")
    evaluate_model(model, X_val_processed, y_val, "validation")
    evaluate_model(model, X_test_processed, y_test, "test")

    plot_confusion_matrix(model, X_test_processed, y_test)
    plot_roc_curve(model, X_test_processed, y_test)

    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "preprocessor": preprocessor,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
        },
        MODELS_PATH / "baseline_logistic_regression.joblib",
    )

    print(f"\nBaseline-модель сохранена: {MODELS_PATH / 'baseline_logistic_regression.joblib'}")


if __name__ == "__main__":
    train_baseline()