from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/processed/cleaned_churn.csv")

Path("reports/figures").mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="Blues_r")

df["ChurnLabel"] = df["Churn"].map({
    0: "Retained",
    1: "Churned"
})

# Chart 1: Churn distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="ChurnLabel")
plt.title("Customer Churn Distribution")
plt.tight_layout()
plt.savefig("reports/figures/churn_distribution.png", dpi=300)
plt.close()

# Chart 2: Contract analysis
plt.figure(figsize=(9, 5))
sns.barplot(data=df, x="Contract", y="Churn")
plt.title("Churn Rate by Contract Type")
plt.ylabel("Churn Rate")
plt.tight_layout()
plt.savefig("reports/figures/contract_churn.png", dpi=300)
plt.close()

# Chart 3: Monthly charges
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="ChurnLabel", y="MonthlyCharges")
plt.title("Monthly Charges by Customer Status")
plt.tight_layout()
plt.savefig("reports/figures/monthly_charges.png", dpi=300)
plt.close()

# Chart 4: Customer tenure
plt.figure(figsize=(10, 5))
sns.histplot(data=df, x="tenure", hue="ChurnLabel", bins=30)
plt.title("Customer Tenure and Churn")
plt.tight_layout()
plt.savefig("reports/figures/tenure_churn.png", dpi=300)
plt.close()

# Chart 5: Correlation heatmap
plt.figure(figsize=(9, 6))
sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("reports/figures/correlation.png", dpi=300)
plt.close()

print("All five visualizations generated successfully")