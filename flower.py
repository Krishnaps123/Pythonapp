import pickle
import streamlit as st
import numpy as np
import os
import pandas as pd

# App title
st.title("🌸 Flower Classification App")

# Name input
name = st.text_input("Type your name here:")
if name:
    st.write("Welcome", name)

# Load the Iris dataset (optional display, not needed for prediction)
try:
    df = pd.read_csv('iris.csv')
    st.write("Iris dataset preview:")
    st.dataframe(df.head())
except FileNotFoundError:
    st.error("CSV file not found. Please ensure 'iris.csv' is in the correct path.")
    st.stop()

# Load the trained model
model_path = os.path.join("model", "iris.pkl")
try:
    with open(model_path, "rb") as f:
        lr_model = pickle.load(f)
except FileNotFoundError:
    st.error("Model file not found. Please ensure 'model/iris.pkl' exists.")
    st.stop()

# Feature inputs
st.subheader("Input Flower Features:")
sl = st.number_input("Insert sepal length (cm)", min_value=0.0, step=0.1)
sw = st.number_input("Insert sepal width (cm)", min_value=0.0, step=0.1)
pl = st.number_input("Insert petal length (cm)", min_value=0.0, step=0.1)
pw = st.number_input("Insert petal width (cm)", min_value=0.0, step=0.1)

# Predict button
if st.button("Predict"):
    input_data = np.array([[sl, sw, pl, pw]])
    prediction = lr_model.predict(input_data)
    st.success(f"The flower is predicted to be: **{prediction[0]}**")
