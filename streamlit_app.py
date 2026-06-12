import streamlit as st
import pickle
import numpy as np


# Load model
scaler = pickle.load(open("Model/standardScaler.pkl", "rb"))
model = pickle.load(open("Model/modelForPrediction.pkl", "rb"))


st.title("Diabetes Prediction System")


Pregnancies = st.number_input("Pregnancies", min_value=0)
Glucose = st.number_input("Glucose")
BloodPressure = st.number_input("Blood Pressure")
SkinThickness = st.number_input("Skin Thickness")
Insulin = st.number_input("Insulin")
BMI = st.number_input("BMI")
DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function")
Age = st.number_input("Age")


if st.button("Predict"):

    input_data = np.array(
        [[Pregnancies,
          Glucose,
          BloodPressure,
          SkinThickness,
          Insulin,
          BMI,
          DiabetesPedigreeFunction,
          Age]]
    )


    # same preprocessing as training
    new_data = scaler.transform(input_data)


    prediction = model.predict(new_data)[0]


    # probability
    probability = model.predict_proba(new_data)[0][1]*100


    if prediction == 1:
        st.error(
            f"Result: Diabetic\n\nConfidence: {probability:.2f}%"
        )
    else:
        st.success(
            f"Result: Non-Diabetic\n\nConfidence: {100-probability:.2f}%"
        )