import pandas as pd


from config import TARGET_COLUMN

from config import (
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Защита от деления на ноль
    df["AvgMonthlyCharge"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    df["TenureYears"] = df["tenure"] / 12

    service_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]

    df["NumServices"] = (
        df[service_columns]
        .apply(lambda column: column.eq("Yes"))
        .sum(axis=1)
    )

    df["IsNewCustomer"] = (df["tenure"] <= 6).astype(int)

    df["HasInternet"] = (df["InternetService"] != "No").astype(int)

    df["MonthlyToTotalRatio"] = df["MonthlyCharges"] / (
        df["TotalCharges"].replace(0, 1)
    )

    return df