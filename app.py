import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model/revenue_model.pkl")

st.title("📺 YouTube Ad Revenue Predictor")

st.sidebar.header("Enter Video Details")

views = st.sidebar.number_input("Views", min_value=0)
likes = st.sidebar.number_input("Likes", min_value=0)
comments = st.sidebar.number_input("Comments", min_value=0)
watch_time = st.sidebar.number_input("Watch Time (minutes)", min_value=0.0)
video_length = st.sidebar.number_input("Video Length (minutes)", min_value=0.0)
subscribers = st.sidebar.number_input("Subscribers", min_value=0)

category = st.sidebar.selectbox("Category", ["Music", "Gaming", "Education", "Entertainment"])
device = st.sidebar.selectbox("Device", ["Mobile", "Desktop", "Tablet"])
country = st.sidebar.selectbox("Country", ["US", "India", "UK", "Canada"])

if st.sidebar.button("Predict Revenue"):

    engagement_rate = (likes + comments) / views if views != 0 else 0

    input_data = pd.DataFrame({
        "views": [views],
        "likes": [likes],
        "comments": [comments],
        "watch_time_minutes": [watch_time],
        "video_length_minutes": [video_length],
        "subscribers": [subscribers],
        "engagement_rate": [engagement_rate],
        "category": [category],
        "device": [device],
        "country": [country]
    })

    prediction = model.predict(input_data)[0]

    st.subheader("💰 Predicted Ad Revenue (USD)")
    st.success(f"${prediction:,.2f}")