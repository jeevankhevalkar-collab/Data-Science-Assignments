import streamlit as st
import pandas as pd
import plotly.express as px

st.title("Data Explorer")
uploaded = st.file_uploader("Upload delivery CSV", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV file to explore delivery data.")
    st.stop()

try:
    df = pd.read_csv(uploaded)
    required = {"restaurant", "delivery_time_min", "order_value_rs"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"CSV is missing columns: {', '.join(sorted(missing))}")
        st.stop()

    st.subheader("Summary Statistics")
    a, b, c = st.columns(3)
    a.metric("Total Orders", f"{len(df):,}")
    b.metric("Average Delivery Time", f"{df['delivery_time_min'].mean():.1f} min")
    c.metric("Total Revenue", f"₹{df['order_value_rs'].sum():,.2f}")
    st.dataframe(df.describe(include="all"), use_container_width=True)

    if "hour_of_day" in df.columns:
        hourly = df.groupby("hour_of_day").size().reset_index(name="orders")
        fig1 = px.line(hourly, x="hour_of_day", y="orders", markers=True, title="Hourly Order Volume")
        st.plotly_chart(fig1, use_container_width=True)
    else:
        st.warning("hour_of_day column is not present; hourly chart cannot be displayed.")

    by_restaurant = df.groupby("restaurant", as_index=False)["delivery_time_min"].mean()
    fig2 = px.bar(by_restaurant, x="restaurant", y="delivery_time_min",
                  title="Average Delivery Time by Restaurant")
    st.plotly_chart(fig2, use_container_width=True)
except (ValueError, pd.errors.ParserError) as exc:
    st.error(f"Could not read CSV: {exc}")
