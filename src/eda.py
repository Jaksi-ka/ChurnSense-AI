import pandas as pd

# Load the dataset
df = pd.read_csv("data/raw/telco_churn.csv")

# Dataset overview
print("\n===== DATASET OVERVIEW =====")
print("Dataset shape:", df.shape)
print(df.head())

# Column information
print("\n===== DATA TYPES =====")
print(df.dtypes)

# Missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# Duplicate records
print("\n===== DUPLICATE RECORDS =====")
print(df.duplicated().sum())

# Statistical summary
print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

# Target variable distribution
print("\n===== CHURN DISTRIBUTION =====")
print(df["Churn"].value_counts())

# Customer churn rate
churn_rate = df["Churn"].eq("Yes").mean() * 100

print(f"\nCustomer Churn Rate: {churn_rate:.2f}%")

# Check invalid TotalCharges values
total_charges = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

print("\n===== INVALID TOTAL CHARGES =====")
print(total_charges.isna().sum())