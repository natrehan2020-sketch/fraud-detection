import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳"
)

st.title("💳 Fraud Detection System")
st.write("Check whether a transaction is fraudulent or genuine.")

# Load dataset
df = pd.read_csv("fraud_dataset.csv")

# Load trained Random Forest model
rfc = joblib.load("rfc.pkl")

# Select transaction
transaction_number = st.number_input(
    "Enter Transaction Number",
    min_value=0,
    max_value=len(df) - 1,
    value=0,
    step=1
)

if st.button("🔍 Check Transaction"):

    transaction = df.drop("Class", axis=1).iloc[[transaction_number]]

    prediction = rfc.predict(transaction)[0]

    if prediction == 1:
        st.error("🚨 FRAUD DETECTED")
    else:
        st.success("✅ NOT FRAUD")

    st.write("Transaction Number:", transaction_number)
    st.write("Predicted Class:", prediction)

    st.subheader("Transaction Details")
    st.dataframe(transaction)
