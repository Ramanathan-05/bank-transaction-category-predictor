from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).with_name("bank_category_model.joblib")

st.set_page_config(page_title="Bank Transaction Category Predictor")
st.title("Bank Transaction Category Predictor")
st.caption("Enter transaction details to predict a category.")

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH.name}")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

# Get the category choices learned by the model
preprocessor = model.named_steps["preprocessor"]
category_pipeline = preprocessor.named_transformers_["categories"]
encoder = category_pipeline.named_steps["onehot"]

transaction_types = sorted(str(value) for value in encoder.categories_[0])
countries = sorted(str(value) for value in encoder.categories_[1])

with st.form("transaction_form"):
    transaction_type = st.selectbox("Transaction Type", transaction_types)
    country = st.selectbox("Location Country", countries)

    debit_amount = st.number_input("Debit Amount", min_value=0.0, value=0.0, step=1.0)
    credit_amount = st.number_input("Credit Amount", min_value=0.0, value=0.0, step=1.0)
    balance = st.number_input("Balance", min_value=0.0, value=0.0, step=10.0)

    description = st.text_input("Transaction Description")

    submitted = st.form_submit_button("Predict category")

if submitted:
    input_data = pd.DataFrame([{
        "Debit Amount": debit_amount,
        "Credit Amount": credit_amount,
        "Balance": balance,
        "Transaction Type": transaction_type,
        "Location Country": country,
        "Transaction Description": description,
    }])

    try:
        prediction = model.predict(input_data)[0]
        st.success(f"Predicted category: **{prediction}**")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            classes = model.named_steps["classifier"].classes_

            top_predictions = sorted(
                zip(classes, probabilities),
                key=lambda item: item[1],
                reverse=True
            )[:5]

            st.subheader("Top category scores")
            scores = pd.DataFrame(
                top_predictions,
                columns=["Category", "Model score"]
            )
            scores["Model score"] = (scores["Model score"] * 100).round(1).astype(str) + "%"
            st.dataframe(scores, hide_index=True, use_container_width=True)

    except Exception as error:
        st.error(f"Prediction failed: {error}")