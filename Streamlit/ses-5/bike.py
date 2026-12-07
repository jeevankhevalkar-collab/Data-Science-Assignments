import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Two-Wheeler Price Estimator", page_icon="🏍️")

st.title("🏍️ Used Two-Wheeler Price Estimator")
st.write("Enter the vehicle details to estimate its resale price.")

@st.cache_resource
def load_model():
    return joblib.load("two_wheeler_model.pkl")

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "Model file not found. Please run `python train_model.py` "
        "to create two_wheeler_model.pkl."
    )
    st.stop()

with st.form("price_estimator_form"):
    age_years = st.number_input(
        "Vehicle age (years)", min_value=1, max_value=12, value=3, step=1
    )
    km_driven = st.number_input(
        "Kilometres driven", min_value=0, max_value=90000, value=15000, step=500
    )
    engine_cc = st.selectbox(
        "Engine capacity (cc)", options=[100, 110, 125, 150, 200, 350], index=3
    )
    owners = st.radio("Number of previous owners", options=[1, 2, 3], horizontal=True)

    submitted = st.form_submit_button("Estimate price")

if submitted:
    if age_years > 5 and km_driven < 5000:
        st.error(
            "These details look inconsistent: a vehicle older than 5 years "
            "should have at least 5,000 km driven. Please correct the values."
        )
    else:
        input_data = pd.DataFrame(
            [[age_years, km_driven, engine_cc, owners]],
            columns=["age_years", "km_driven", "engine_cc", "owners"],
        )
        predicted_price = model.predict(input_data)[0]
        rounded_price = int(round(predicted_price / 100) * 100)
        st.success(f"Estimated price: Rs {rounded_price:,.0f}")
