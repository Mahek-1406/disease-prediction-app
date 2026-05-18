#Disease Risk Prediction

import streamlit as st
import pickle
import numpy as np

model = pickle.load(open("model.pkl", "rb"))

st.title("🩺 Disease Risk Prediction")

st.write("Enter your health details:")

age = st.number_input("Age", 1, 100)
bmi = st.number_input("BMI", 10.0, 50.0)
glucose = st.number_input("Glucose Level", 50, 200)
bp = st.number_input("Blood Pressure", 60, 150)

if st.button("Predict Risk"):
    input_data = np.array([[age, bmi, glucose, bp]])
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠ High Risk of Disease")
    else:
        st.success("✅ Low Risk of Disease")