from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from feature_engineering import add_features


from config import (
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
)


def load_clean_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print("Загружены очищенные данные:", df.shape)
    return df


def prepare_features(df: pd.DataFrame):
    df = df.copy()

    # Создаём дополнительные признаки
    df = add_features(df)

    # Убираем идентификатор клиента: он не должен быть признаком модели
    df = df.drop(columns=["customerID"])

    # Целевая переменная
    y = (df[TARGET_COLUMN] == "Yes").astype(int)
    X = df.drop(columns=[TARGET_COLUMN])

    numeric_features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "AvgMonthlyCharge",
        "TenureYears",
        "NumServices",
        "IsNewCustomer",
        "HasInternet",
        "MonthlyToTotalRatio",
    ]
    categorical_features = [
        column
        for column in X.columns
        if column not in numeric_features
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )

    # Сначала делим данные, и только потом обучаем препроцессор на train
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    # 1. Обучаем препроцессор ТОЛЬКО на тренировочных данных
    preprocessor.fit(X_train)

    # 2. Применяем обученный препроцессор ко всем выборкам
    X_train_processed = preprocessor.transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)
    print("\nДоля Churn = 1:")
    print("Train:", y_train.mean().round(3))
    print("Validation:", y_val.mean().round(3))
    print("Test:", y_test.mean().round(3))

    # Возвращаем уже обработанные массивы
    return (
        X_train_processed,
        X_val_processed,
        X_test_processed,
        y_train,
        y_val,
        y_test,
        preprocessor,
        numeric_features,
        categorical_features,
    )


if __name__ == "__main__":
    df = load_clean_data(PROCESSED_DATA_PATH)
    prepare_features(df)