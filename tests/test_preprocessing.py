from pathlib import Path

import pandas as pd
import pytest
import joblib
import numpy as np

BASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def cleaned_data():
    return pd.read_csv(
        BASE / "data/processed/cleaned_churn.csv"
    )


def test_dataset_exists():
    assert (
        BASE / "data/processed/cleaned_churn.csv"
    ).exists()


def test_dataset_not_empty(cleaned_data):
    assert not cleaned_data.empty


def test_missing_values(cleaned_data):
    assert cleaned_data.isnull().sum().sum() == 0


def test_target_column(cleaned_data):
    assert "Churn" in cleaned_data.columns


def test_target_values(cleaned_data):
    assert cleaned_data["Churn"].nunique() == 2


def test_total_charges(cleaned_data):
    assert pd.api.types.is_numeric_dtype(
        cleaned_data["TotalCharges"]
    )


def test_monthly_charges(cleaned_data):
    assert (cleaned_data["MonthlyCharges"] >= 0).all()


def test_tenure(cleaned_data):
    assert (cleaned_data["tenure"] >= 0).all()


def test_model_exists():
    assert (BASE / "models/best_model.joblib").exists()


def test_model_prediction(cleaned_data):
    model = joblib.load(
        BASE / "models/best_model.joblib"
    )

    features = cleaned_data.drop(columns=["Churn"])
    probabilities = model.predict_proba(features.head(10))

    assert probabilities.shape == (10, 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.allclose(probabilities.sum(axis=1), 1)