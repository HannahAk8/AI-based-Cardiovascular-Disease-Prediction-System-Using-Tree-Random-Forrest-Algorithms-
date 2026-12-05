import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Cardiovascular Disease Predictor")
st.title(" Cardiovascular Disease Prediction Survey")
st.write("Fill out the survey below to predict cardiovascular risk using our Random Forest model.")

model = joblib.load("heart_model.pkl")
features = joblib.load("features.pkl")

st.subheader("Patient Information!!")
user_data = {}
for col in features:
    user_data[col] = st.number_input(f"{col}", value=0.0)

if st.button("Predict Risk", type="primary"): #this is basically the submit button in the code before it caltuates your analysis
    input_df = pd.DataFrame([user_data])
    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]
    
    if prediction == 1:
        st.error(f" High Cardiovascular Risk . . .! (Confidence: {prob:.1%})")
    else:
        st.success(f" Low Cardiovascular Risk ! (Confidence: {1 - prob:.1%})")
