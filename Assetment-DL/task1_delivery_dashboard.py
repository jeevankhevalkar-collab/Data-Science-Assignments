import streamlit as st
import pandas as pd

st.set_page_config(page_title="Delivery Summary Dashboard", layout="wide")
st.title("Food Delivery — Summary Dashboard")
uploaded_file = st.file_uploader("Upload delivery CSV file", type=["csv"])

if uploaded_file is None:
    st.info("Please upload a food delivery CSV file to view the dashboard.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
    required = {"city", "restaurant", "delivery_time_min", "order_value_rs"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"Missing required columns: {', '.join(sorted(missing))}")
        st.stop()

    cities = sorted(df["city"].dropna().astype(str).unique())
    if not cities:
        st.warning("No city values were found in the uploaded file.")
        st.stop()

    selected_city = st.sidebar.selectbox("Select City", cities)
    filtered = df[df["city"].astype(str) == selected_city]

    total_orders = len(filtered)
    avg_delivery = filtered["delivery_time_min"].mean()
    total_revenue = filtered["order_value_rs"].sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Orders", f"{total_orders:,}")
    c2.metric("Average Delivery Time", f"{avg_delivery:.1f} min" if pd.notna(avg_delivery) else "N/A")
    c3.metric("Total Revenue", f"₹{total_revenue:,.2f}")

    st.subheader(f"Orders per Restaurant — {selected_city}")
    chart_data = filtered.groupby("restaurant").size().rename("Order Count")
    st.bar_chart(chart_data)
    with st.expander("View filtered data"):
        st.dataframe(filtered, use_container_width=True)
except (ValueError, pd.errors.ParserError) as exc:
    st.error(f"Unable to read the CSV file: {exc}")
