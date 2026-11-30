from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import (
    FIGURES_PATH,
    MODELS_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
)
from features import load_clean_data, prepare_features
from model import ChurnClassifier


def create_dataloaders(
    X_train,
    X_val,
    y_train,
    y_val,
    batch_size: int = 64,
):
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val.values, dtype=torch.float32).view(-1, 1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, val_loader


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs: int = 100,
    learning_rate: float = 0.001,
    patience: int = 10,
):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate,
    weight_decay=1e-4,
)

    best_val_auc = 0.0
    best_epoch = 0
    patience_counter = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_auc": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * X_batch.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                logits = model(X_batch)
                loss = criterion(logits, y_batch)

                val_loss += loss.item() * X_batch.size(0)

                probs = torch.sigmoid(logits).cpu().numpy()
                labels = y_batch.cpu().numpy()

                all_probs.extend(probs.flatten())
                all_labels.extend(labels.flatten())

        val_loss /= len(val_loader.dataset)
        val_auc = roc_auc_score(all_labels, all_probs)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss: {train_loss:.4f} | "
            f"val_loss: {val_loss:.4f} | "
            f"val_auc: {val_auc:.4f}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            patience_counter = 0

            torch.save(model.state_dict(), MODELS_PATH / "best_churn_model.pt")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\nEarly stopping на эпохе {epoch}")
            break

    print(f"\nЛучшая validation ROC-AUC: {best_val_auc:.4f} на эпохе {best_epoch}")

    return history, best_val_auc


def evaluate_model(model, X_test, y_test, device):
    model.eval()

    X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_array = y_test.values

    with torch.no_grad():
        logits = model(X_test_tensor)
        probabilities = torch.sigmoid(logits).cpu().numpy().flatten()

    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test_array, predictions),
        "precision": precision_score(y_test_array, predictions),
        "recall": recall_score(y_test_array, predictions),
        "f1": f1_score(y_test_array, predictions),
        "roc_auc": roc_auc_score(y_test_array, probabilities),
    }

    print("\nМетрики PyTorch-модели на test:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test_array,
            predictions,
            target_names=["No churn", "Churn"],
        )
    )

    return metrics, probabilities


def plot_training_history(history) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss во время обучения")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["val_auc"], label="Validation ROC-AUC")
    plt.xlabel("Epoch")
    plt.ylabel("ROC-AUC")
    plt.title("Качество модели")
    plt.legend()

    plt.tight_layout()
    plt.savefig(FIGURES_PATH / "pytorch_training_history.png", dpi=300)
    plt.show()


def train_pytorch_model():
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство обучения: {device}")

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

    train_loader, val_loader = create_dataloaders(
        X_train_processed,
        X_val_processed,
        y_train,
        y_val,
    )

    input_dim = X_train_processed.shape[1]
    print(f"Количество признаков после кодирования: {input_dim}")

    model = ChurnClassifier(input_dim=input_dim).to(device)

    history, best_val_auc = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=200,
        learning_rate=0.0003,
        patience=25,
    )

    model.load_state_dict(
        torch.load(
            MODELS_PATH / "best_churn_model.pt",
            map_location=device,
        )
    )

    metrics, probabilities = evaluate_model(
        model=model,
        X_test=X_test_processed,
        y_test=y_test,
        device=device,
    )

    plot_training_history(history)

    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "input_dim": input_dim,
        },
        MODELS_PATH / "pytorch_preprocessor.joblib",
    )

    print(f"\nМодель сохранена: {MODELS_PATH / 'best_churn_model.pt'}")
    print(f"Препроцессор сохранён: {MODELS_PATH / 'pytorch_preprocessor.joblib'}")


if __name__ == "__main__":
    train_pytorch_model()