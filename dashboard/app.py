from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

BASE = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="ChurnSense AI",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def load_data():
    return pd.read_csv(
        BASE / "data/raw/telco_churn.csv"
    )


@st.cache_resource
def load_model():
    return joblib.load(
        BASE / "models/best_model.joblib"
    )


df = load_data()

# Sidebar navigation

st.sidebar.title("ChurnSense AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Business Overview",
        "Customer Analytics",
        "Model Performance",
        "Churn Prediction",
        "Explainable AI"
    ]
)

st.title("ChurnSense AI")

st.caption(
    "Intelligent Customer Churn Prediction "
    "and Retention Analytics"
)

# =====================================
# BUSINESS OVERVIEW
# =====================================

if page == "Business Overview":

    st.header("Business Overview")

    total = len(df)
    churned = df["Churn"].eq("Yes").sum()
    churn_rate = churned / total * 100

    revenue = df.loc[
        df["Churn"] == "Yes",
        "MonthlyCharges"
    ].sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Churn Rate", f"{churn_rate:.2f}%")
    c4.metric(
        "Churned Monthly Charges",
        f"${revenue:,.2f}"
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            df,
            names="Churn",
            hole=0.5,
            title="Customer Retention Overview",
            color="Churn",
            color_discrete_map={
                "No": "#2563EB",
                "Yes": "#38BDF8"
            }
        )

        st.plotly_chart(fig)

    with col2:

        contract = (
            df.assign(
                ChurnFlag=df["Churn"].eq("Yes")
            )
            .groupby("Contract")["ChurnFlag"]
            .mean()
            .mul(100)
            .reset_index(name="Churn Rate")
        )

        fig = px.bar(
            contract,
            x="Contract",
            y="Churn Rate",
            color="Contract",
            title="Churn Rate by Contract"
        )

        st.plotly_chart(fig)

# =====================================
# CUSTOMER ANALYTICS
# =====================================

elif page == "Customer Analytics":

    st.header("Customer Analytics")

    feature = st.selectbox(
        "Select customer feature",
        [
            "Contract",
            "InternetService",
            "PaymentMethod",
            "OnlineSecurity",
            "TechSupport"
        ]
    )

    summary = (
        df.assign(
            ChurnFlag=df["Churn"].eq("Yes")
        )
        .groupby(feature)["ChurnFlag"]
        .mean()
        .mul(100)
        .reset_index(name="Churn Rate")
    )

    fig = px.bar(
        summary,
        x=feature,
        y="Churn Rate",
        color=feature,
        title=f"Churn Rate by {feature}"
    )

    st.plotly_chart(fig)

    fig = px.box(
        df,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        title="Monthly Charges and Churn"
    )

    st.plotly_chart(fig)

# =====================================
# MODEL PERFORMANCE
# =====================================

elif page == "Model Performance":

    st.header("Machine Learning Performance")

    results = pd.read_csv(
        BASE / "reports/model_comparison.csv"
    )

    st.dataframe(results)

    st.subheader("ROC Curve Comparison")

    st.image(
        str(
            BASE /
            "reports/evaluation/roc_comparison.png"
        )
    )

    st.success("Selected Model: XGBoost")

# =====================================
# CUSTOMER CHURN PREDICTION
# =====================================

elif page == "Churn Prediction":

    st.header("Customer Churn Prediction")

    model = load_model()

    cleaned = pd.read_csv(
        BASE / "data/processed/cleaned_churn.csv"
    )

    feature_data = cleaned.drop(columns=["Churn"])

    mode = st.radio(
        "Select Prediction Mode",
        [
            "Existing Customer",
            "New Customer - Manual Input"
        ],
        horizontal=True
    )

    # Existing customer prediction

    if mode == "Existing Customer":

        st.info(
            "Select an existing customer record."
        )

        customer = st.number_input(
            "Customer record number",
            min_value=1,
            max_value=len(cleaned),
            value=1
        )

        features = feature_data.iloc[
            [customer - 1]
        ]

        st.dataframe(features)

        predict = st.button(
            "Predict Churn Risk",
            type="primary"
        )

    # Manual customer prediction

    else:

        st.info(
            "Enter new customer details "
            "to estimate churn risk."
        )

        customer_input = {}

        with st.form("customer_prediction_form"):

            col1, col2 = st.columns(2)

            for i, column in enumerate(
                feature_data.columns
            ):

                with col1 if i % 2 == 0 else col2:

                    if column == "SeniorCitizen":

                        senior = st.selectbox(
                            "Senior Citizen",
                            ["No", "Yes"]
                        )

                        customer_input[column] = (
                            1 if senior == "Yes" else 0
                        )

                    elif column == "tenure":

                        customer_input[column] = (
                            st.number_input(
                                "Tenure (months)",
                                min_value=0,
                                max_value=120,
                                value=2
                            )
                        )

                    elif column in [
                        "MonthlyCharges",
                        "TotalCharges"
                    ]:

                        customer_input[column] = (
                            st.number_input(
                                column,
                                min_value=0.0,
                                value=(
                                    95.0
                                    if column == "MonthlyCharges"
                                    else 190.0
                                ),
                                step=0.5
                            )
                        )

                    elif pd.api.types.is_numeric_dtype(
                        feature_data[column]
                    ):

                        customer_input[column] = (
                            st.number_input(
                                column,
                                value=float(
                                    feature_data[column]
                                    .median()
                                )
                            )
                        )

                    else:

                        options = sorted(
                            feature_data[column]
                            .dropna()
                            .unique()
                            .tolist()
                        )

                        customer_input[column] = (
                            st.selectbox(
                                column,
                                options
                            )
                        )

            predict = st.form_submit_button(
                "Predict Churn Risk",
                type="primary"
            )

        features = pd.DataFrame(
            [customer_input],
            columns=feature_data.columns
        )

        features = features.astype(
            feature_data.dtypes
        )

    # Prediction results

    if predict:

        try:

            probability = float(
                model.predict_proba(features)[0][1]
            )

            st.divider()

            st.subheader("Prediction Results")

            c1, c2 = st.columns(2)

            c1.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

            c2.metric(
                "Retention Probability",
                f"{(1 - probability) * 100:.2f}%"
            )

            st.progress(probability)

            st.subheader("Risk Classification")

            if probability >= 0.7:

                st.error("High Churn Risk")

                st.subheader(
                    "Recommended Retention Strategies"
                )

                st.markdown("""
                - Offer personalized loyalty discounts.
                - Contact the customer proactively.
                - Provide contract upgrade incentives.
                - Offer additional technical support.
                """)

            elif probability >= 0.4:

                st.warning("Moderate Churn Risk")

                st.subheader(
                    "Recommended Retention Strategies"
                )

                st.markdown("""
                - Monitor customer satisfaction.
                - Offer personalized service packages.
                - Provide targeted promotional offers.
                """)

            else:

                st.success("Low Churn Risk")

                st.subheader(
                    "Recommended Retention Strategies"
                )

                st.markdown("""
                - Maintain service quality.
                - Provide loyalty rewards.
                - Encourage long-term engagement.
                """)

            st.caption(
                "Risk categories and retention strategies "
                "are based on predefined business rules. "
                "Model probabilities are estimates."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

# =====================================
# EXPLAINABLE AI
# =====================================

elif page == "Explainable AI":

    st.header("SHAP Explainable AI")

    st.subheader("Global Feature Importance")

    st.image(
        str(
            BASE /
            "reports/shap/feature_importance.png"
        )
    )

    st.subheader("SHAP Summary")

    st.image(
        str(
            BASE /
            "reports/shap/shap_summary.png"
        )
    )

    st.subheader("Example Customer Explanation")

    st.image(
        str(
            BASE /
            "reports/shap/customer_explanation.png"
        )
    )

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "Developed by Jaksika Sivakumar | ChurnSense AI"
)