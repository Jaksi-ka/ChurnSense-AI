from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

# Load dataset and best model
df = pd.read_csv("data/processed/cleaned_churn.csv")

pipeline = joblib.load("models/best_model.joblib")

X = df.drop(columns=["Churn"])
y = df["Churn"]

# Reproduce the original split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Extract preprocessing and classifier
preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["classifier"]

# Select customers for explanation
sample = X_test.sample(
    n=500,
    random_state=42
)

X_transformed = preprocessor.transform(sample)

if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

X_transformed = pd.DataFrame(
    X_transformed,
    columns=feature_names
)

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

shap_values = explainer(X_transformed)

# Create output folder
Path("reports/shap").mkdir(
    parents=True,
    exist_ok=True
)

# Global feature importance
shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.tight_layout()
plt.savefig(
    "reports/shap/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# SHAP summary plot
shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.tight_layout()
plt.savefig(
    "reports/shap/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Individual customer explanation
shap.plots.waterfall(
    shap_values[0],
    max_display=12,
    show=False
)

plt.tight_layout()
plt.savefig(
    "reports/shap/customer_explanation.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Export feature importance
importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": np.abs(
        shap_values.values
    ).mean(axis=0)
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

importance.to_csv(
    "reports/shap/feature_importance.csv",
    index=False
)

print("\n===== TOP 10 CHURN DRIVERS =====")
print(importance.head(10).to_string(index=False))

print("\nSHAP analysis completed successfully")