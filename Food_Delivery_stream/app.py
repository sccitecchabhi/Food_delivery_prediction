from pathlib import Path

import streamlit as st

IMAGE = Path(__file__).parent / "profile.jpg"

st.title("🍔 Food Delivery Time Prediction")
st.markdown("#### :orange[How long will your food take to arrive? Let Machine Learning answer.] 🚴")

if IMAGE.exists():
    st.image(str(IMAGE), width="stretch")

st.divider()

c1, c2, c3, c4 = st.columns(4)
c1.metric("📦 Orders Analysed", "9,819", border=True)
c2.metric("🏙️ Cities", "5", border=True)
c3.metric("🎯 Best R² Score", "0.924", border=True)
c4.metric("⏱️ Avg Error", "2.73 min", border=True)

st.header("🎯 Business Problem")
st.info(
    "Inaccurate delivery estimates frustrate customers and reduce trust. "
    "The goal of this project is to predict **delivery time in minutes** "
    "using order, partner, traffic and weather information."
)

st.header("🔍 Key Factors Affecting Delivery Time")
factors = [
    ("📍 Distance", "The strongest factor. Longer distance means longer delivery."),
    ("🚦 Traffic", "A traffic jam adds about 15 minutes compared with low traffic."),
    ("🍳 Preparation", "Longer food preparation leads to later delivery."),
    ("🛵 Vehicle", "Motorcycles are the fastest and bicycles the slowest."),
    ("🌧️ Weather", "Storms and rain slow down deliveries."),
    ("🕗 Time of Day", "Lunch and dinner peaks take longer."),
]
cols = st.columns(3)
for i, (title, text) in enumerate(factors):
    with cols[i % 3].container(border=True):
        st.subheader(title)
        st.write(text)

st.header("⚙️ Project Workflow")
st.markdown("**Raw Data → Cleaning → EDA → Feature Engineering → Model Training → Deployment**")

st.header("🤖 Models Used in This App")
t1, t2, t3 = st.tabs(["🏆 Tuned Gradient Boosting", "Gradient Boosting", "Linear Regression"])
t1.success("Best model: R² 0.924, MAE 2.73 minutes")
t2.write("R² 0.917, MAE 2.87 minutes")
t3.write("R² 0.869, MAE 3.58 minutes. A simple and easy to explain model.")

st.divider()
st.page_link("pages/prediction.py", label="**Predict your delivery time**", icon="🚀")
st.caption("Built with Python, Scikit-learn and Streamlit")
