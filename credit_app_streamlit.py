
import streamlit as st
import pandas as pd
import joblib

st.title('Credit Card Approval Prediction')

model = joblib.load('models/best_model.joblib')

age = st.number_input('Age', 18, 100, 30)
income = st.number_input('Income', 1000, 500000, 50000)
emp = st.selectbox('EmploymentLength', ['<1','1-3','3-5','5-10','10+'])
ch = st.selectbox('CreditHistory', ['good','bad','unknown'])
loan = st.number_input('LoanAmount', 500, 100000, 5000)
purpose = st.selectbox('Purpose', ['car','education','home','personal','business'])
gender = st.selectbox('Gender', ['M','F'])
married = st.selectbox('Married', ['Y','N'])

df = pd.DataFrame([{
    'Age': age,
    'Income': income,
    'EmploymentLength': emp,
    'CreditHistory': ch,
    'LoanAmount': loan,
    'Purpose': purpose,
    'Gender': gender,
    'Married': married
}])

if st.button('Predict'):
    pred = model.predict(df)[0]
    st.success("APPROVED" if pred==1 else "DENIED")
