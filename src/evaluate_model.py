from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_churn.csv")

X = df.drop(columns=["Churn"])
y = df["Churn"]

# Reproduce the original dataset split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained models
models = {
    "Logistic Regression": joblib.load(
        "models/logistic_regression.joblib"
    ),
    "Random Forest": joblib.load(
        "models/random_forest.joblib"
    ),
    "XGBoost": joblib.load(
        "models/xgboost.joblib"
    )
}

Path("reports/evaluation").mkdir(
    parents=True, exist_ok=True
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

# Evaluate each model
for name, model in models.items():

    print(f"\n===== {name} =====")

    predictions = model.predict(X_test)

    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    filename = name.lower().replace(" ", "_")

    # Save confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["Retained", "Churned"],
        cmap="Blues"
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        f"reports/evaluation/{filename}_matrix.png",
        dpi=300
    )

    plt.close()

    # Cross-validation on training data
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc"
    )

    results.append({
        "Model": name,
        "Mean CV ROC AUC": scores.mean(),
        "CV Standard Deviation": scores.std()
    })

# Compare ROC curves
fig, ax = plt.subplots(figsize=(9, 6))

for name, model in models.items():

    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test,
        name=name,
        ax=ax
    )

ax.plot([0, 1], [0, 1], "k--")
ax.set_title("ROC Curve - Model Comparison")

plt.tight_layout()
plt.savefig(
    "reports/evaluation/roc_comparison.png",
    dpi=300
)
plt.close()

# Select preferred model using cross-validation
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Mean CV ROC AUC",
    ascending=False
)

results_df.to_csv(
    "reports/evaluation/cross_validation.csv",
    index=False
)

best_model_name = results_df.iloc[0]["Model"]

joblib.dump(
    models[best_model_name],
    "models/best_model.joblib"
)

print("\n===== CROSS-VALIDATION RESULTS =====")
print(results_df.round(4).to_string(index=False))

print("\nBest model:", best_model_name)
print("Model evaluation completed successfully")