import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Society Power Dashboard", page_icon="⚡", layout="wide")

BLOCK_COLORS = {
    "A": "#2563EB",
    "B": "#16A34A",
    "C": "#F59E0B",
    "D": "#DC2626",
}

@st.cache_data
def load_data():
    data = pd.read_csv("society_power.csv", parse_dates=["month"])
    return data

df = load_data()

st.title("⚡ Society Power Consumption Dashboard")
st.caption("Monthly electricity usage and billing across Blocks A–D")

# Filters
left, right = st.columns(2)
with left:
    column = st.selectbox(
        "Choose metric",
        options=["units_kwh", "bill_inr"],
        format_func=lambda x: "Units (kWh)" if x == "units_kwh" else "Bill (₹)",
    )
with right:
    selected_block = st.radio(
        "Choose blocks",
        options=["All blocks", "A", "B", "C", "D"],
        horizontal=True,
    )

plot_data = df if selected_block == "All blocks" else df[df["block"] == selected_block]
metric_label = "Units (kWh)" if column == "units_kwh" else "Bill (₹)"

st.subheader(f"Monthly {metric_label} by Block")
line_fig = px.line(
    plot_data,
    x="month",
    y=column,
    color="block",
    markers=True,
    color_discrete_map=BLOCK_COLORS,
    labels={"month": "Month", "units_kwh": "Units (kWh)", "bill_inr": "Bill (₹)", "block": "Block"},
    title=f"Monthly {metric_label} by Block",
    hover_data={"month": "|%b %Y", "block": True, column: ":,.2f"},
)
line_fig.update_layout(legend_title_text="Block", hovermode="x unified")
st.plotly_chart(line_fig, use_container_width=True)

st.subheader("Total Units by Block (24 Months)")
block_totals = (
    df.groupby("block", as_index=False)["units_kwh"]
      .sum()
      .sort_values("units_kwh", ascending=False)
)
bar_fig = px.bar(
    block_totals,
    x="block",
    y="units_kwh",
    color="block",
    color_discrete_map=BLOCK_COLORS,
    category_orders={"block": block_totals["block"].tolist()},
    labels={"block": "Block", "units_kwh": "Total Units (kWh)"},
    title="Total Electricity Consumption by Block",
    hover_data={"units_kwh": ":,.2f"},
)
bar_fig.update_layout(showlegend=False)
st.plotly_chart(bar_fig, use_container_width=True)

st.subheader("Society-wide Units per Month")
monthly_totals = (
    df.groupby("month", as_index=False)["units_kwh"]
      .sum()
      .sort_values("month")
)
st.area_chart(monthly_totals.set_index("month")["units_kwh"], y_label="Units (kWh)")

st.subheader("Quick Summary")
total_units = df["units_kwh"].sum()
total_bill = df["bill_inr"].sum()
m1, m2, m3 = st.columns(3)
m1.metric("Total consumption", f"{total_units:,.0f} kWh")
m2.metric("Total electricity bill", f"₹{total_bill:,.0f}")
m3.metric("Average monthly usage", f"{monthly_totals['units_kwh'].mean():,.0f} kWh")
