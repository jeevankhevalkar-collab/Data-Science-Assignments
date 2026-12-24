import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Delivery Time Prediction")
st.title("Delivery Time Prediction")

@st.cache_resource
def load_model():
    return joblib.load("delivery_model.pkl")

distance = st.slider("Distance (km)", min_value=1, max_value=50, value=5)
order_value = st.number_input("Order Value (₹)", min_value=1.0, value=400.0, step=50.0)
time_of_day = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])

if st.button("Predict Delivery Time"):
    try:
        model = load_model()
        time_code = {"Morning": 0, "Afternoon": 1, "Evening": 2, "Night": 3}[time_of_day]
        features = np.array([[distance, order_value, time_code]], dtype=float)
        prediction = float(model.predict(features)[0])
        st.success(f"Estimated delivery time: {prediction:.2f} minutes")
    except (ValueError, OSError, FileNotFoundError, EOFError) as exc:
        st.error(f"Could not load the model or make a prediction. Run train_delivery_model.py first. Details: {exc}")
