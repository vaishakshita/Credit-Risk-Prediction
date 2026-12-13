import streamlit as st
import pandas as pd
import joblib

# Load saved model
artifact = joblib.load("credit_risk_model.pkl")

model = artifact["model"]
threshold = artifact["threshold"]

# Page configuration
st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="💳",
    layout="wide"
)

st.title("Credit Risk Prediction System")
st.write(
    "Predict whether a customer is likely to default "
    "on their credit card payment."
)

st.divider()

st.subheader("Customer Information")

# Customer details
col1, col2, col3 = st.columns(3)

with col1:
    limit_bal = st.number_input(
        "Credit Limit",
        min_value=0,
        value=50000,
        step=10000
    )

    sex = st.selectbox(
    "Gender",
    options=[1, 2],
    format_func=lambda x: {
        1: "Male",
        2: "Female"
    }[x]
)

    education = st.selectbox(
    "Education",
    options=[1, 2, 3, 4, 5, 6, 0],
    format_func=lambda x: {
        1: "Graduate School",
        2: "University",
        3: "High School",
        4: "Others",
        5: "Unknown",
        6: "Unknown",
        0: "Unknown"
    }[x]
)

with col2:
    marriage = st.selectbox(
    "Marital Status",
    options=[1, 2, 3, 0],
    format_func=lambda x: {
        1: "Married",
        2: "Single",
        3: "Others",
        0: "Unknown"
    }[x]
)

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

st.info("Enter the customer's repayment status, bill amounts and payment amounts in the next section.")

st.divider()
st.subheader("Repayment History")

st.caption(
    "Enter the repayment status for the current and previous six months."
)

col1, col2, col3 = st.columns(3)

with col1:
    pay_0 = st.selectbox("September Repayment Status (PAY_0)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    pay_2 = st.selectbox("August Repayment Status (PAY_2)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])

with col2:
    pay_3 = st.selectbox("July Repayment Status (PAY_3)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    pay_4 = st.selectbox("June Repayment Status (PAY_4)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])

with col3:
    pay_5 = st.selectbox("May Repayment Status (PAY_5)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    pay_6 = st.selectbox("April Repayment Status (PAY_6)", [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8])

st.divider()
st.subheader("Bill Amounts")

col1, col2, col3 = st.columns(3)

with col1:
    bill_amt1 = st.number_input("September Bill Amount", value=0)
    bill_amt2 = st.number_input("August Bill Amount", value=0)

with col2:
    bill_amt3 = st.number_input("July Bill Amount", value=0)
    bill_amt4 = st.number_input("June Bill Amount", value=0)

with col3:
    bill_amt5 = st.number_input("May Bill Amount", value=0)
    bill_amt6 = st.number_input("April Bill Amount", value=0)


st.subheader("Previous Payment Amounts")

col1, col2, col3 = st.columns(3)

with col1:
    pay_amt1 = st.number_input("September Payment", value=0)
    pay_amt2 = st.number_input("August Payment", value=0)

with col2:
    pay_amt3 = st.number_input("July Payment", value=0)
    pay_amt4 = st.number_input("June Payment", value=0)

with col3:
    pay_amt5 = st.number_input("May Payment", value=0)
    pay_amt6 = st.number_input("April Payment", value=0)

st.divider()

st.subheader("Credit Risk Assessment")

if st.button("Predict Credit Risk", type="primary"):

    # Create input dataframe
    input_data = pd.DataFrame([{
        "LIMIT_BAL": limit_bal,
        "SEX": sex,
        "EDUCATION": education,
        "MARRIAGE": marriage,
        "AGE": age,
        "PAY_0": pay_0,
        "PAY_2": pay_2,
        "PAY_3": pay_3,
        "PAY_4": pay_4,
        "PAY_5": pay_5,
        "PAY_6": pay_6,
        "BILL_AMT1": bill_amt1,
        "BILL_AMT2": bill_amt2,
        "BILL_AMT3": bill_amt3,
        "BILL_AMT4": bill_amt4,
        "BILL_AMT5": bill_amt5,
        "BILL_AMT6": bill_amt6,
        "PAY_AMT1": pay_amt1,
        "PAY_AMT2": pay_amt2,
        "PAY_AMT3": pay_amt3,
        "PAY_AMT4": pay_amt4,
        "PAY_AMT5": pay_amt5,
        "PAY_AMT6": pay_amt6
    }])

    # Ensure correct feature order
    input_data = input_data[[
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]]

    # Predict probability
    probability = model.predict_proba(input_data)[0][1]

    # Apply selected threshold
    prediction = int(probability >= threshold)

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Potential Defaulter")
    else:
        st.success("Non-Defaulter")

    st.progress(float(probability))

    if probability >= 0.5:
        st.caption("The estimated probability is above the selected classification threshold.")
    else:
        st.caption("The estimated probability is below the selected classification threshold.")

    
    st.metric(
    label="Estimated Default Probability",
    value=f"{probability * 100:.2f}%")

st.divider()

st.caption(
    "Disclaimer: This application is an academic machine learning "
    "prototype. Predictions are estimates based on historical data "
    "and should not be treated as actual financial or credit decisions."
)
