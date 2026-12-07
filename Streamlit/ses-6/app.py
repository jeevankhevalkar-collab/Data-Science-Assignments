from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "two_wheeler_model.pkl"
FEATURES_PATH = BASE_DIR / "model_features.pkl"
MEDIANS_PATH = BASE_DIR / "feature_medians.pkl"

st.set_page_config(page_title="Two Wheeler Price Prediction", page_icon="🏍️")
st.title("🏍️ Two Wheeler Price Prediction")
st.write("Enter bike details to estimate its selling price.")

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    medians = joblib.load(MEDIANS_PATH)
    return model, features, medians

if not all(p.exists() for p in [MODEL_PATH, FEATURES_PATH, MEDIANS_PATH]):
    st.error("Model files nahi mile. Pehle train_model.py run karein.")
    st.stop()

model, features, medians = load_model()

age = st.number_input("Bike Age (Years)", min_value=0, max_value=50, value=3)
km_driven = st.number_input("Kilometers Driven", min_value=0, value=15000, step=1000)
engine_cc = st.number_input("Engine Capacity (CC)", min_value=50, max_value=2000, value=150, step=10)
owner = st.number_input("Number of Owners", min_value=1, max_value=10, value=1)

if st.button("Predict Price", type="primary"):
    X = pd.DataFrame(
        [[age, km_driven, engine_cc, owner]],
        columns=features
    )
    X = X.fillna(medians)

    estimate = float(model.predict(X)[0])

    # Predictions from every tree using the same one-row input.
    tree_predictions = np.array([
        tree.predict(X.to_numpy())[0] for tree in model.estimators_
    ])
    lower = float(np.percentile(tree_predictions, 10))
    upper = float(np.percentile(tree_predictions, 90))

    st.success(f"Estimated Bike Price: ₹{estimate:,.0f}")
    st.subheader(f"Likely Price Range: ₹{lower:,.0f} – ₹{upper:,.0f}")
    st.caption("Range uses the 10th and 90th percentiles of individual tree predictions.")
