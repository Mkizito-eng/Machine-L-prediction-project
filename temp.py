import streamlit as st
import pickle
import numpy as np

# Load the saved model
with open('Save.pkl', 'rb') as f:  # Ensure Save.pkl is in the same folder as this script
    model = pickle.load(f)

# App title and description
st.title("Welcome to the Obesity Classification Model")
st.write("Enter your details below to predict obesity classification.")

# Collect user inputs
weight = st.number_input("Weight (kg)", value=0.0, min_value=0.0)
height = st.number_input("Height (m)", value=0.0, min_value=0.0)
age = st.number_input("Age (years)", value=0.0, min_value=0.0)

# Use radio buttons for gender instead of number input
gender = st.radio("Gender", options=["Male", "Female"])

# Convert gender to numeric (assuming model was trained that way)
gender_value = 1 if gender == "Male" else 0

# Button to trigger prediction
if st.button("Predict"):
    # Prepare input data (4 features)
    input_data = np.array([[weight, height, age, gender_value]])

    # Ensure correct shape
    st.write(f"Input shape: {input_data.shape} (Model expects {model.n_features_in_} features)")

    # Make prediction
    prediction = model.predict(input_data)

    # Display result
    st.success(f"Predicted Obesity Class: {prediction[0]}")