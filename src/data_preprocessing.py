from pathlib import Path

import pandas as pd


def clean_data(df):
    df = df.copy()

    # Remove duplicate records
    df = df.drop_duplicates()

    # Convert TotalCharges into numeric format
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Customers with zero tenure have no accumulated charges
    mask = df["TotalCharges"].isna() & df["tenure"].eq(0)
    df.loc[mask, "TotalCharges"] = 0

    # Remove any remaining invalid TotalCharges records
    df = df.dropna(subset=["TotalCharges"])

    # Remove unnecessary customer identifier
    df = df.drop(columns=["customerID"])

    # Convert target variable into binary values
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


if __name__ == "__main__":

    df = pd.read_csv("data/raw/telco_churn.csv")

    print("Original dataset:", df.shape)

    cleaned_df = clean_data(df)

    Path("data/processed").mkdir(
        parents=True, exist_ok=True
    )

    cleaned_df.to_csv(
        "data/processed/cleaned_churn.csv",
        index=False
    )

    print("Cleaned dataset:", cleaned_df.shape)
    print("Missing values:", cleaned_df.isna().sum().sum())
    print("Data cleaning completed successfully")