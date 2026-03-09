import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load saved model and feature columns
with open("finalized_RFmodel.sav", "rb") as f:
    model = pickle.load(f)

with open("rf_feature_columns.pkl", "rb") as f:
    feature_columns = pickle.load(f)

st.title("❤️ Heart Disease Prediction App")

st.write("Enter patient details below:")

# --- Input fields ---
age = st.number_input("Age", min_value=1, max_value=120, value=50)
sex = st.selectbox("Sex", ["Male", "Female"])
chest_pain_type = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"])
resting_blood_pressure = st.number_input("Resting Blood Pressure", min_value=50, max_value=250, value=120)
cholestoral = st.number_input("Cholestoral", min_value=100, max_value=600, value=200)
fasting_blood_sugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", [0,1])
rest_ecg = st.selectbox("Rest ECG", ["Normal", "ST-T Abnormality", "Left Ventricular Hypertrophy"])
max_heart_rate = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
exercise_induced_angina = st.selectbox("Exercise Induced Angina?", [0,1])
oldpeak = st.number_input("Oldpeak", min_value=0.0, max_value=10.0, value=1.0)
slope = st.selectbox("Slope of ST Segment", ["Upsloping", "Flat", "Downsloping"])
vessels_colored_by_flourosopy = st.number_input("Vessels Colored by Flourosopy (0-3)", min_value=0, max_value=3, value=0)
thalassemia = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversable Defect"])

# --- Prepare input data ---
raw_features = {
    'age': age,
    'sex': sex,
    'chest_pain_type': chest_pain_type,
    'resting_blood_pressure': resting_blood_pressure,
    'cholestoral': cholestoral,
    'fasting_blood_sugar': fasting_blood_sugar,
    'rest_ecg': rest_ecg,
    'Max_heart_rate': max_heart_rate,
    'exercise_induced_angina': exercise_induced_angina,
    'oldpeak': oldpeak,
    'slope': slope,
    'vessels_colored_by_flourosopy': vessels_colored_by_flourosopy,
    'thalassemia': thalassemia
}

# Convert to DataFrame
input_df = pd.DataFrame([raw_features])

# One-hot encode
input_df_encoded = pd.get_dummies(input_df)

# Add missing columns
input_df_encoded = input_df_encoded.reindex(columns=feature_columns, fill_value=0)

# --- Prediction ---
if st.button("Predict"):
    prediction = model.predict(input_df_encoded)
    probability = model.predict_proba(input_df_encoded)[0]

    if prediction[0] == 1:
        st.error(f"🔴 Heart Disease Detected! Probability: {probability[1]:.2f}")
    else:
        st.success(f"🟢 No Heart Disease. Probability: {probability[0]:.2f}")
