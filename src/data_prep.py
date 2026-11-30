from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import (
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    REPORTS_FIGURES_PATH,
    TARGET_COLUMN,
)


def load_raw_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    print("Размер датасета:", df.shape)
    print("\nПервые 5 строк:")
    print(df.head())

    print("\nТипы данных:")
    print(df.dtypes)

    print("\nПропуски по колонкам:")
    print(df.isna().sum())

    print("\nКоличество дубликатов:", df.duplicated().sum())

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # TotalCharges может содержать пробелы вместо чисел
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Обычно пропуски возникают у новых клиентов с tenure = 0
    missing_total_charges = df["TotalCharges"].isna().sum()
    print(f"\nПропусков в TotalCharges: {missing_total_charges}")

    if missing_total_charges:
        print(df.loc[df["TotalCharges"].isna(), 
                     ["customerID", "tenure", "MonthlyCharges", "TotalCharges"]])

    # Для новых клиентов логично принять TotalCharges = 0
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Проверяем целевую переменную
    print("\nРаспределение целевой переменной:")
    print(df[TARGET_COLUMN].value_counts(normalize=True))

    return df


def plot_target_distribution(df: pd.DataFrame) -> None:
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(
    data=df,
    x=TARGET_COLUMN,
    hue=TARGET_COLUMN,
    palette="Set2",
    legend=False,
    )

    total = len(df)
    for container in ax.containers:
        ax.bar_label(container, labels=[
            f"{value} ({value / total:.1%})"
            for value in [int(v.get_height()) for v in container]
        ])

    plt.title("Распределение клиентов по оттоку")
    plt.xlabel("Churn")
    plt.ylabel("Количество клиентов")
    plt.tight_layout()
    plt.savefig(REPORTS_FIGURES_PATH / "target_distribution.png", dpi=300)
    plt.show()


def plot_numeric_features(df: pd.DataFrame) -> None:
    numeric_columns = ["tenure", "MonthlyCharges", "TotalCharges"]

    for column in numeric_columns:
        plt.figure(figsize=(8, 4))
        sns.histplot(data=df, x=column, hue=TARGET_COLUMN, kde=True, bins=30)
        plt.title(f"Распределение {column} по Churn")
        plt.tight_layout()
        plt.savefig(REPORTS_FIGURES_PATH / f"{column}_distribution.png", dpi=300)
        plt.show()


def plot_categorical_churn_rates(df: pd.DataFrame) -> None:
    categorical_columns = [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "TechSupport",
        "OnlineSecurity",
        "PaperlessBilling",
    ]

    for column in categorical_columns:
        churn_rate = (
            df.groupby(column)[TARGET_COLUMN]
            .value_counts(normalize=True)
            .unstack()
            .get("Yes", pd.Series(dtype=float))
        )

        plt.figure(figsize=(9, 4))
        churn_rate.sort_values(ascending=False).plot(kind="bar", color="#d95f02")
        plt.title(f"Доля оттока по признаку: {column}")
        plt.ylabel("Доля клиентов с Churn = Yes")
        plt.xlabel(column)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(REPORTS_FIGURES_PATH / f"churn_rate_{column}.png", dpi=300)
        plt.show()


def save_processed_data(df: pd.DataFrame) -> None:
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"\nОчищенные данные сохранены: {PROCESSED_DATA_PATH}")


def run_eda() -> pd.DataFrame:
    df = load_raw_data(RAW_DATA_PATH)
    df = clean_data(df)

    REPORTS_FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    plot_target_distribution(df)
    plot_numeric_features(df)
    plot_categorical_churn_rates(df)

    save_processed_data(df)

    return df


if __name__ == "__main__":
    run_eda()