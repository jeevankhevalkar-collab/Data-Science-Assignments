from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(layout="wide")

folder = Path(__file__).parent


@st.cache_resource
def load_model():
    return joblib.load(folder / "gym_churn_model.joblib")


@st.cache_data
def load_data():
    return pd.read_csv(folder / "gym_members.csv")


model = load_model()
df = load_data()

st.title("Gym Churn Predictor")

with st.sidebar:
    st.header("Member details")
    age = st.number_input("Age", min_value=18, max_value=60, value=30)
    visits_per_week = st.slider("Visits per week", 0, 7, 3)
    months_active = st.slider("Months active", 1, 36, 12)
    monthly_fee_inr = st.selectbox("Monthly fee (Rs)", [800, 1200, 1800])

tab1, tab2 = st.tabs(["Check a member", "Gym overview"])

with tab1:
    X = pd.DataFrame(
        [[age, visits_per_week, months_active, monthly_fee_inr]],
        columns=["age", "visits_per_week", "months_active", "monthly_fee_inr"],
    )
    risk = model.predict_proba(X)[0][1]

    st.metric("Churn risk", str(round(risk * 100, 1)) + "%")
    if risk < 0.30:
        st.success("Low risk - this member is likely to stay.")
    else:
        st.error("High risk - this member may leave.")

with tab2:
    col1, col2 = st.columns(2)

    with col1:
        rate = df.groupby("monthly_fee_inr")["churned"].mean().reset_index()
        rate["churned"] = rate["churned"] * 100
        fig_bar = px.bar(
            rate, x="monthly_fee_inr", y="churned",
            title="Churn rate by monthly fee",
            labels={"monthly_fee_inr": "Monthly fee (Rs)", "churned": "Churn rate (%)"},
        )
        fig_bar.update_xaxes(type="category")
        st.plotly_chart(fig_bar)

    with col2:
        hist_df = df.copy()
        hist_df["status"] = hist_df["churned"].map({0: "Stayed", 1: "Churned"})
        fig_hist = px.histogram(
            hist_df, x="visits_per_week", color="status", barmode="group",
            title="Visits per week by churn status",
            labels={"visits_per_week": "Visits per week", "count": "Members"},
        )
        st.plotly_chart(fig_hist)
