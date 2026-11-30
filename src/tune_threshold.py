import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score

from config import (
    MODELS_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
)
from features import load_clean_data, prepare_features
from model import ChurnClassifier


def find_best_threshold(y_true, probabilities):
    thresholds = np.arange(0.20, 0.81, 0.01)

    results = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        results.append(
            {
                "threshold": threshold,
                "precision": precision_score(
                    y_true,
                    predictions,
                    zero_division=0,
                ),
                "recall": recall_score(
                    y_true,
                    predictions,
                    zero_division=0,
                ),
                "f1": f1_score(
                    y_true,
                    predictions,
                    zero_division=0,
                ),
            }
        )

    results.sort(key=lambda item: item["f1"], reverse=True)

    print("Топ-10 порогов по F1 на validation:")
    print("threshold | precision | recall | f1")

    for item in results[:10]:
        print(
            f"{item['threshold']:.2f}      | "
            f"{item['precision']:.4f}    | "
            f"{item['recall']:.4f} | "
            f"{item['f1']:.4f}"
        )

    best = results[0]

    print(
        f"\nЛучший порог: {best['threshold']:.2f} | "
        f"F1: {best['f1']:.4f} | "
        f"Precision: {best['precision']:.4f} | "
        f"Recall: {best['recall']:.4f}"
    )

    return best["threshold"]


def main():
    torch.manual_seed(RANDOM_STATE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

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

    input_dim = X_val.shape[1]

    print(f"Количество признаков в validation: {input_dim}")

    X_val_processed = X_val
    X_test_processed = X_test

    model = ChurnClassifier(input_dim=input_dim).to(device)

    state_dict = torch.load(
        MODELS_PATH / "best_churn_model.pt",
        map_location=device,
    )

    model.load_state_dict(state_dict)
    model.eval()

    X_val_tensor = torch.tensor(
        X_val_processed,
        dtype=torch.float32,
    ).to(device)

    with torch.no_grad():
        logits = model(X_val_tensor)
        val_probabilities = torch.sigmoid(logits).cpu().numpy().flatten()

    best_threshold = find_best_threshold(
        y_true=y_val.values,
        probabilities=val_probabilities,
    )

    X_test_tensor = torch.tensor(
        X_test_processed,
        dtype=torch.float32,
    ).to(device)

    with torch.no_grad():
        logits = model(X_test_tensor)
        test_probabilities = torch.sigmoid(logits).cpu().numpy().flatten()

    test_predictions = (test_probabilities >= best_threshold).astype(int)

    print("\nМетрики на test с подобранным порогом:")
    print(f"Порог: {best_threshold:.2f}")
    print(
        "Precision:",
        f"{precision_score(y_test, test_predictions, zero_division=0):.4f}",
    )
    print(
        "Recall:",
        f"{recall_score(y_test, test_predictions, zero_division=0):.4f}",
    )
    print(
        "F1:",
        f"{f1_score(y_test, test_predictions, zero_division=0):.4f}",
    )


if __name__ == "__main__":
    main()