import streamlit as st

st.set_page_config(
    page_title="Food Delivery Time Prediction",
    page_icon="🍔",
    layout="wide"
)

pages = [
    st.Page("pages/Introduction.py", title="Introduction", icon="👤"),
    st.Page("pages/EDA.py", title="EDA", icon="📊"),
    st.Page("pages/prediction.py", title="Food Delivery Prediction", icon="🚴")
]

nav = st.navigation(pages)
nav.run()