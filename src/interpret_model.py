import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from config import (
    FIGURES_PATH,
    MODELS_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
)
from features import load_clean_data, prepare_features
from model import ChurnClassifier


class PyTorchWrapper:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    def predict_proba(self, X):
        X_tensor = torch.tensor(
            np.asarray(X, dtype=np.float32),
            device=self.device,
        )

        with torch.no_grad():
            logits = self.model(X_tensor)
            probabilities = torch.sigmoid(logits).cpu().numpy().flatten()

        return np.column_stack([
            1 - probabilities,
            probabilities,
        ])

    def predict(self, X):
        probabilities = self.predict_proba(X)[:, 1]
        return (probabilities >= 0.5).astype(int)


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

    X_val = X_val.values if hasattr(X_val, "values") else X_val
    X_test = X_test.values if hasattr(X_test, "values") else X_test

    input_dim = X_val.shape[1]

    model = ChurnClassifier(input_dim=input_dim).to(device)

    state_dict = torch.load(
        MODELS_PATH / "best_churn_model.pt",
        map_location=device,
    )

    model.load_state_dict(state_dict)
    model.eval()

    wrapped_model = PyTorchWrapper(model, device)

    probabilities = wrapped_model.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, probabilities)

    print(f"\nTest ROC-AUC: {test_auc:.4f}")

    print("\nСчитаю permutation importance. Это может занять несколько минут...")

    result = permutation_importance(
        wrapped_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    feature_names = [f"feature_{index}" for index in range(input_dim)]

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values(
        by="importance_mean",
        ascending=False,
    )

    print("\nТоп-20 важных признаков:")
    print(importance_df.head(20))

    top_features = importance_df.head(20).iloc[::-1]

    plt.figure(figsize=(10, 8))
    plt.barh(
        top_features["feature"],
        top_features["importance_mean"],
        xerr=top_features["importance_std"],
        color="#2a9d8f",
    )
    plt.xlabel("Permutation importance (ROC-AUC)")
    plt.title("Важность признаков для PyTorch-модели")
    plt.tight_layout()
    plt.savefig(
        FIGURES_PATH / "pytorch_permutation_importance.png",
        dpi=300,
    )
    plt.show()

    FIGURES_PATH.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(
        FIGURES_PATH / "pytorch_feature_importance.csv",
        index=False,
    )

    print(
        "\nФайлы сохранены:\n"
        f"{FIGURES_PATH / 'pytorch_permutation_importance.png'}\n"
        f"{FIGURES_PATH / 'pytorch_feature_importance.csv'}"
    )


if __name__ == "__main__":
    main()