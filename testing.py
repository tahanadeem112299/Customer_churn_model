import joblib
import pandas as pd
import streamlit as st

st.title("Telecom Customer Churn Model")
model = joblib.load("telecom_model.pkl")

gender = st.selectbox("Select Gender:", ['Male', 'Female'])
binary_Citizen = st.selectbox("Senior citizen?", ['Yes', 'No'])
SeniorCitizen = 1 if binary_Citizen == 'Yes' else 0

Partner = st.selectbox("Have you partners:", ['Yes', 'No'])
Dependents = st.selectbox("Dependents?:", ['Yes', 'No'])
tenure = st.number_input("Tenure (0 or 1):", min_value=0, max_value=1)

InternetService = st.selectbox("Select Internet Service you use:", ['No', 'DSL', 'FiberOptics'])
OnlineSecurity = st.selectbox("Use Online Security:", ['Yes', 'No'])
OnlineBackup = st.selectbox("Have Online Backup?:", ['Yes', 'No'])
DeviceProtection = st.selectbox("Device Protection Service:", ['Yes', 'No'])
TechSupport = st.selectbox("Have Tech Support?:", ['Yes', 'No'])
StreamingTV = st.selectbox("Use Streaming TV?:", ['Yes', 'No'])
StreamingMovies = st.selectbox("Use Movies Streaming?:", ['Yes', 'No'])
Contract = st.selectbox("Select Contract:", ['Month-to-month', 'Two year', 'One year'])
PaperlessBilling = st.selectbox("Use Paperless Billing?:", ['Yes', 'No'])
PaymentMethod = st.selectbox("Payment Method:", ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
MonthlyCharges = st.number_input("Enter Monthly Charges:", min_value=0.0, step=0.01)
TotalCharges = st.number_input("Enter Total Charges:", min_value=0.0, step=0.01)

data = pd.DataFrame({
    'gender': [gender],
    'SeniorCitizen': [SeniorCitizen],
    'Partner': [Partner],
    'Dependents': [Dependents],
    'InternetService': [InternetService],
    'OnlineSecurity': [OnlineSecurity],
    'OnlineBackup': [OnlineBackup],
    'DeviceProtection': [DeviceProtection],
    'TechSupport': [TechSupport],
    'StreamingTV': [StreamingTV],
    'StreamingMovies': [StreamingMovies],
    'tenure': [tenure],
    'Contract': [Contract],
    'PaperlessBilling': [PaperlessBilling],
    'PaymentMethod': [PaymentMethod],
    'MonthlyCharges': [MonthlyCharges],
    'TotalCharges': [TotalCharges]

})

if st.button("Predict"):
    prediction = model.predict(data)
    probab = model.predict_proba(data)
    for pre, pro in zip(prediction, probab):
        if pre==1:
            st.success(f"{pro[1]*100:.2f}% chances that customer will churn")
        else:
            st.success(f"{pro[0]*100:.2f}% chances that customer will not churn")