
<div align="center">

# 📊 ChurnSense AI

### Intelligent Customer Churn Prediction & Retention Analytics

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-2563EB?style=for-the-badge)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-336791?style=for-the-badge)
![SHAP](https://img.shields.io/badge/Explainable_AI-7C3AED?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-10_Passed-success?style=for-the-badge)

An end-to-end machine learning and business intelligence system designed to identify customer churn risk, explain model predictions, and support customer retention strategies.

</div>

---

## 📌 Project Overview

ChurnSense AI combines machine learning, business analytics, SQL, and Explainable AI to help businesses understand customer behaviour and identify customers who may discontinue their services.

The application provides an interactive dashboard for customer analysis, churn risk prediction, model evaluation, and retention recommendations.

## 🎯 Project Objectives

- Predict customer churn using machine learning.
- Identify important factors associated with customer churn.
- Analyse customer behaviour using SQL.
- Compare multiple classification algorithms.
- Explain model predictions using SHAP.
- Provide actionable customer retention recommendations.
- Develop an interactive Streamlit dashboard.

## 📊 Dataset Overview

The project uses a Telco Customer Churn dataset.

| Indicator | Value |
|---|---:|
| Total Customers | 7,043 |
| Churned Customers | 1,869 |
| Retained Customers | 5,174 |
| Customer Churn Rate | 26.54% |
| Churned Monthly Charges | $139,130.85 |

## 💡 Key Business Insights

- Month-to-month contract customers have a churn rate of 42.71%.
- Two-year contract customers have a churn rate of 2.83%.
- Fibre optic customers have a churn rate of 41.89%.
- Electronic check users have a churn rate of 45.29%.
- Customers who churn tend to have higher monthly charges.

These findings represent observed associations rather than causal relationships.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Raw Customer Dataset] --> B[Data Cleaning]
    B --> C[Exploratory Data Analysis]
    B --> D[SQL Business Analytics]
    B --> E[Machine Learning Pipeline]
    E --> F[Logistic Regression]
    E --> G[Random Forest]
    E --> H[XGBoost]
    F --> I[Model Evaluation]
    G --> I
    H --> I
    I --> J[Selected Model]
    J --> K[SHAP Explainable AI]
    J --> L[Churn Prediction]
    C --> M[Streamlit Dashboard]
    D --> M
    K --> M
    L --> M
    M --> N[Retention Recommendations]
```

## 🤖 Machine Learning Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8421 |
| Random Forest | 0.7835 | 0.6186 | 0.4813 | 0.5414 | 0.8206 |
| XGBoost | 0.8055 | 0.6701 | 0.5267 | 0.5898 | 0.8438 |

### Selected Model: XGBoost

XGBoost was selected based on its highest observed ROC-AUC score and precision among the evaluated models.

Logistic Regression achieved higher recall and F1-score, demonstrating an important trade-off between model evaluation metrics.

## 🧠 Explainable AI

SHAP is used to improve model interpretability through:

- Global feature importance
- SHAP summary visualisations
- Individual customer prediction explanations

This allows users to explore the factors influencing model predictions.

## 🖥️ Interactive Dashboard

The Streamlit application includes five main sections:

### 1. Business Overview

Customer statistics, churn rates, monthly charges, and retention analysis.

### 2. Customer Analytics

Interactive customer segmentation and behavioural analysis.

### 3. Model Performance

Classification metrics and ROC curve comparison.

### 4. Churn Prediction

Customer risk prediction using existing customer records or manually entered customer information.

### 5. Explainable AI

SHAP visualisations for understanding model behaviour.

## 🔮 Prediction Demonstration

| Test Scenario | Churn Probability | Retention Probability | Risk |
|---|---:|---:|---|
| High-risk customer | 74.16% | 25.84% | High |
| Low-risk customer | 0.42% | 99.58% | Low |

These are illustrative model predictions, not guarantees of actual customer behaviour.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Visualisation | Matplotlib, Plotly |
| Database | SQLite, SQL |
| Dashboard | Streamlit |
| Testing | Pytest |
| Development | VS Code, Ubuntu WSL |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
ChurnSense-AI/
├── dashboard/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── reports/
│   ├── figures/
│   ├── evaluation/
│   └── shap/
├── sql/
│   └── customer_analysis.sql
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── visualize_data.py
│   ├── run_sql.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── explain_model.py
├── tests/
│   └── test_preprocessing.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 🚀 Installation and Usage

Create a Python virtual environment:

```bash
python3 -m venv churnsense
source churnsense/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the authorised source dataset at:

```text
data/raw/telco_churn.csv
```

Run the data and machine learning pipeline:

```bash
python src/data_preprocessing.py
python src/eda.py
python src/visualize_data.py
python src/run_sql.py
python src/train_model.py
python src/evaluate_model.py
python src/explain_model.py
```

Launch the dashboard:

```bash
python -m streamlit run dashboard/app.py
```

## 🧪 Automated Testing

The project includes automated tests covering:

- Dataset availability
- Missing values
- Target variable validation
- Numerical data types
- Customer charges and tenure
- Model availability
- Prediction probability validation

Run the tests:

```bash
python -m pytest tests/test_preprocessing.py -v
```

Latest local test result:

**10 tests passed in 3.72 seconds.**

## ⚠️ Limitations

- The model is trained on a historical customer dataset.
- Predictions may not generalise to other businesses.
- Risk thresholds require further business validation.
- Probability calibration and external validation are future improvements.
- The large Random Forest artifact is excluded from version control and can be regenerated through model training.

## 🔭 Future Enhancements

- Real-time customer monitoring
- Automated retention campaigns
- REST API integration
- Cloud deployment
- Model drift detection
- Hyperparameter optimisation
- Probability calibration

## 📸 Dashboard Screenshots

### Business Overview

![Business Overview](screenshots/business_overview.png)

### Customer Analytics

![Customer Analytics](screenshots/customer_analytics.png)

### Machine Learning Performance

![Model Performance](screenshots/model_performance.png)

### Manual Customer Input

![Manual Customer Input](screenshots/manual_customer_input.png)

![Customer Features](screenshots/customer_input_features.png)

### Customer Churn Prediction

![Churn Prediction](screenshots/churn_prediction.png)

### SHAP Explainable AI

![Explainable AI](screenshots/explainable_ai.png)

## 👩‍💻 Author

**Jaksika Sivakumar**

AI & Data Science | Machine Learning | Python | NLP

GitHub: [Jaksi-ka](https://github.com/Jaksi-ka)

---

<div align="center">

### Turning Customer Data into Intelligent Business Decisions

⭐ Star this repository if you find the project useful!

</div>
