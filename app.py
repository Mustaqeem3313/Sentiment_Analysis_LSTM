import streamlit as st
from tensorflow.keras.models import load_model
import pickle
import re
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Load Model and Tokenizer
# -----------------------------
@st.cache_resource
def load_resources():
    model = load_model("models/sentiment_model_v2.h5")
    with open("models/tokenizer_v2.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

model, tokenizer = load_resources()

# -----------------------------
# Text Cleaning Function
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# -----------------------------
# Predict Function
# -----------------------------
def predict_sentiment(review):
    cleaned = clean_text(review)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=200)
    prob = model.predict(padded)[0][0]

    if prob >= 0.6:
        sentiment = "Positive 😊"
    elif prob <= 0.4:
        sentiment = "Negative 😞"
    else:
        sentiment = "Neutral 😐"

    return sentiment, float(prob)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🎬 IMDb Movie Review Sentiment Analyzer")
st.markdown("Enter a movie review below to analyze its sentiment using an LSTM model.")

user_input = st.text_area("🗣️ Enter your movie review here:", height=150)

if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a review first.")
    else:
        sentiment, score = predict_sentiment(user_input)
        st.subheader(f"Prediction: {sentiment}")
        st.write(f"**Confidence Score:** {score:.4f}")

st.markdown("---")
st.caption("Model trained on IMDb dataset using LSTM — built by Mustaqeem Shaikh 💡")
