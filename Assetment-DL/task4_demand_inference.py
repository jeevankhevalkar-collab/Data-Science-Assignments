import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import tensorflow as tf
import joblib

st.set_page_config(page_title="Demand Classification", layout="wide")
st.title("Food Delivery Demand Predictor")

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("demand_model.keras")
    scaler = joblib.load("demand_scaler.pkl")
    return model, scaler

hour = st.slider("Hour of Day", 0, 23, 12)
day_name = st.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
temperature = st.number_input("Temperature (°C)", min_value=10.0, max_value=45.0, value=30.0)

if st.button("Predict Demand"):
    try:
        model, scaler = load_assets()
        day_code = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].index(day_name)
        values = np.array([[hour, day_code, temperature]], dtype="float32").reshape(1, 3)
        probabilities = model.predict(scaler.transform(values), verbose=0)[0]
        labels = ["Low", "Medium", "High"]
        predicted = labels[int(np.argmax(probabilities))]
        confidence = float(np.max(probabilities)) * 100
        if predicted == "High":
            st.warning(f"Predicted demand: {predicted} ({confidence:.2f}% confidence)")
        else:
            st.success(f"Predicted demand: {predicted} ({confidence:.2f}% confidence)")
        chart = pd.DataFrame({"Demand Class": labels, "Probability": probabilities})
        fig = px.bar(chart, x="Demand Class", y="Probability", title="Demand Class Probability Scores")
        st.plotly_chart(fig, use_container_width=True)
    except (OSError, ValueError, ImportError) as exc:
        st.error(f"Model could not be loaded or prediction failed. Run train_demand_model.py first. Details: {exc}")
