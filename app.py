
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Newspaper Analyzer", layout="wide")

st.title("📰 Newspaper Circulation Analyzer")

@st.cache_resource
def load_model():
    return joblib.load("newspaper_prediction_model.pkl")

model = load_model()

st.subheader("Sunday Value Prediction")

daily = st.number_input(
    "Enter Daily Newspaper Value",
    min_value=0.0,
    value=500.0
)

if st.button("Predict Sunday Value"):
    prediction = model.predict(
        pd.DataFrame({"daily": [daily]})
    )[0]
    st.success(f"Predicted Sunday Value: {prediction:.2f}")

st.divider()

st.subheader("Newspaper Dataset Analysis")

df = pd.read_csv("NewspaperData.csv")

st.dataframe(df, use_container_width=True)

st.bar_chart(df.set_index("Newspaper")[["daily", "sunday"]])
