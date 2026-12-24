import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import tensorflow as tf
import joblib

st.title("Demand Predictor")

@st.cache_resource
def load_assets():
    return tf.keras.models.load_model("demand_model.keras"), joblib.load("demand_scaler.pkl")

hour = st.slider("Hour of Day", 0, 23, 12)
day = st.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
temp = st.number_input("Temperature (°C)", min_value=10.0, max_value=45.0, value=30.0)

if st.button("Predict Demand"):
    try:
        model, scaler = load_assets()
        day_code = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].index(day)
        x = scaler.transform(np.array([[hour, day_code, temp]], dtype="float32").reshape(1, 3))
        probs = model.predict(x, verbose=0)[0]
        names = ["Low", "Medium", "High"]
        result = names[int(np.argmax(probs))]
        st.success(f"Predicted demand: {result} | Confidence: {max(probs)*100:.2f}%")
        fig = px.bar(pd.DataFrame({"Class": names, "Probability": probs}),
                     x="Class", y="Probability", title="Per-class Confidence")
        st.plotly_chart(fig, use_container_width=True)
    except (OSError, ValueError, ImportError) as exc:
        st.error(f"Model unavailable. Run train_demand_model.py first. Details: {exc}")
