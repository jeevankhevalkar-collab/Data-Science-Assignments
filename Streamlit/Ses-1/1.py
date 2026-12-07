import streamlit as st
import datetime

st.set_page_config(page_title="Chai Junction", page_icon="☕")

st.title("Hello, Streamlit")
st.write("My name is Jeevan Khevalkar")

st.title("☕ Chai Junction")
st.write("Welcome to Chai Junction!")

st.header("Menu")

st.markdown("""
- **Masala Chai** - ₹25
- Adrak Chai - ₹15
- Elaichi Chai - ₹20
- **Chocolate Chai** - ₹30
- Lemon Tea - ₹15
- Green Tea - ₹25
- Special Kulhad Chai - ₹35
""")

st.write("Opening Hours: 7:00 AM to 10:00 PM")

current_time = datetime.datetime.now().strftime("%H:%M:%S")
st.write(f"Last updated: {current_time}")

st.caption("Thank you for visiting Chai Junction! ☕")
st.caption("Made with Python and Streamlit")
