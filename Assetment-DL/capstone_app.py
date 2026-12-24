import streamlit as st

st.set_page_config(page_title="Food Delivery Intelligence", page_icon="🍔", layout="wide")
st.title("🍔 Food Delivery Intelligence Dashboard")
st.write(
    "Welcome to the Food Delivery Intelligence platform. Use the sidebar pages to explore "
    "delivery data, predict demand with a trained ANN, and review model information."
)
st.subheader("Platform Modules")
c1, c2, c3 = st.columns(3)
c1.metric("App Pages", "4")
c2.metric("Prediction Classes", "3")
c3.metric("Data Source", "CSV Upload")
st.info("Open Data Explorer, Demand Predictor, or Model Info from the Streamlit sidebar.")
