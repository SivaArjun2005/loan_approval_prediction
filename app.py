
import streamlit as st
import numpy as np
import pickle

# Load model and encoders
with open("models/loan_approval_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("models/encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

st.title("🏦 Loan Approval Predictor")
st.write("Enter applicant details to predict if the loan will be approved.")

# User inputs
credit_score = st.slider("Credit Score", 300, 850, 650)
income = st.number_input("Annual Income ($)", min_value=10000, max_value=200000, value=50000)
loan_amount = st.number_input("Loan Amount ($)", min_value=1000, max_value=100000, value=10000)
employment_status = st.selectbox("Employment Status", ["Employed", "Unemployed", "Self-Employed"])
dti_ratio = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.3)
education_level = st.selectbox("Education Level", ["High School", "Bachelor", "Master", "PhD"])

# Encode inputs
employment_encoded = encoders["employment_status"].transform([employment_status])[0]
education_encoded = encoders["education_level"].transform([education_level])[0]

# Make prediction
if st.button("Predict"):
    features = np.array([[credit_score, income, loan_amount, employment_encoded, dti_ratio, education_encoded]])
    prediction = model.predict(features)[0]
    result = "✅ Approved" if prediction == 1 else "❌ Not Approved"
    st.subheader(f"Prediction: {result}")
