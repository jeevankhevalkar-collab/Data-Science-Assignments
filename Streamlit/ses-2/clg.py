import streamlit as st  # noqa: I001
import pandas as pd

# Page Configuration
st.set_page_config(
    page_title="College Fest Booking Desk", page_icon="🎉", layout="wide"
)

st.title("🎉 College Fest Booking Desk")
st.write("Welcome to the Annual College Fest 2026!")

# Initialize session state
if "bookings" not in st.session_state:
    st.session_state["bookings"] = []

# Event prices
event_prices = {
    "Music Night": 200,
 
    "Dance Night": 300,
}

# All inputs in the sidebar
with st.sidebar:
    st.header("🎟️ Booking Details")

    visitor_name = st.text_input("Visitor Name")

    tickets = st.number_input(
        "Number of Tickets", min_value=1, max_value=10, value=1, step=1
    )

    event = st.selectbox("Select Event", list(event_prices.keys()))

    visitor_type = st.radio("Visitor Type", ["Student", "Guest"])

    coupons = st.slider("Food Coupons", min_value=0, max_value=5, value=0)

# Calculate ticket amount, discount, coupons and final total
ticket_amount = event_prices[event] * tickets
discount = ticket_amount * 0.10 if visitor_type == "Student" else 0
coupon_amount = coupons * 40
final_total = ticket_amount - discount + coupon_amount

# Display current booking calculation in four columns
st.header("💰 Booking Summary")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Ticket Amount", f"Rs {ticket_amount:.0f}")
col2.metric("Discount", f"Rs {discount:.0f}")
col3.metric("Coupon Amount", f"Rs {coupon_amount:.0f}")
col4.metric("Final Total", f"Rs {final_total:.0f}")

st.divider()

# Save booking
if st.button("➕ Add Booking"):
    if not visitor_name.strip():
        st.warning("Please enter visitor name.")
    else:
        st.session_state["bookings"].append(
            {
                "Visitor Name": visitor_name.strip(),
                "Event": event,
                "Final Total": final_total,
            }
        )
        st.success("Booking added successfully!")

# Display saved bookings
st.header("📋 Saved Bookings")

if st.session_state["bookings"]:
    bookings_df = pd.DataFrame(st.session_state["bookings"])
    st.write(bookings_df)

    booking_count = len(st.session_state["bookings"])
    grand_total = sum(
        booking["Final Total"] for booking in st.session_state["bookings"]
    )

    total_col1, total_col2 = st.columns(2)
    total_col1.metric("Booking Count", booking_count)
    total_col2.metric("Grand Total", f"Rs {grand_total:.0f}")
else:
    st.info("No bookings added yet.")
