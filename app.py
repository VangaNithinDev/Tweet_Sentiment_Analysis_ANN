import io
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Sentiment AI Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "model.keras"
CLASS_NAMES = ["Negative", "Neutral", "Positive"]
CLASS_EMOJI = {"Negative": "🔴", "Neutral": "🟡", "Positive": "🟢"}
CLASS_COLORS = {"Negative": "#E05260", "Neutral": "#D9A441", "Positive": "#20A477"}

st.markdown("""
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1320px;}
[data-testid="stSidebar"] {border-right: 1px solid var(--border-color, rgba(128,128,128,.22));}
.hero {
    padding: 1.45rem 1.6rem; border-radius: 20px; margin-bottom: 1.2rem;
    background: linear-gradient(120deg, color-mix(in srgb, var(--primary-color) 16%, var(--secondary-background-color)),
    var(--secondary-background-color));
    border: 1px solid var(--primary-color);
}
.hero-kicker {font-size:.78rem; letter-spacing:.13em; text-transform:uppercase; font-weight:700; color:var(--primary-color);}
.hero h1 {font-size:2.15rem; margin:.35rem 0 .4rem 0; letter-spacing:-.04em;}
.hero p {margin:0; color:var(--text-color); opacity:.82;}
.metric-card {
    padding:1rem 1.1rem; border-radius:15px; background:var(--secondary-background-color);
    border:1px solid var(--border-color, rgba(128,128,128,.22)); min-height:105px;
}
.metric-label {font-size:.78rem; opacity:.7; margin-bottom:.35rem;}
.metric-value {font-size:1.55rem; font-weight:750; letter-spacing:-.03em;}
.result-card {
    border:1px solid var(--border-color, rgba(128,128,128,.22)); border-radius:18px;
    padding:1.2rem; background:var(--secondary-background-color);
}
.small-muted {opacity:.7; font-size:.86rem;}
div.stButton > button {border-radius:11px; font-weight:650; min-height:2.8rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the trained sentiment model...")
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def predict_texts(model, texts):
    """
    Predict sentiment for one or more raw tweets.

    The model includes its TextVectorization layer, so it accepts raw
    text strings. Always pass a batch of strings as a TensorFlow string tensor.
    """
    if isinstance(texts, str):
        texts = [texts]

    input_text = tf.convert_to_tensor(texts, dtype=tf.string)

    # Run inference and convert the model output to a NumPy array.
    model_output = model(input_text, training=False)
    predictions = np.asarray(model_output)

    # Expected output: (number_of_tweets, 3)
    if predictions.ndim != 2 or predictions.shape[1] != len(CLASS_NAMES):
        raise ValueError(
            "Expected model output with 3 class probabilities; "
            f"received shape {predictions.shape}."
        )

    return predictions


def record_prediction(text, probs):
    idx = int(np.argmax(probs))
    st.session_state.history.insert(0, {
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Tweet": text,
        "Sentiment": CLASS_NAMES[idx],
        "Confidence": float(probs[idx]),
    })
    st.session_state.history = st.session_state.history[:30]


if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

with st.sidebar:
    st.markdown("## ✦ Sentiment AI")
    st.caption("ANN-powered Twitter sentiment classifier")
    st.divider()
    st.markdown("### About this tool")
    st.write(
        "This application reads a tweet and estimates whether its overall sentiment "
        "is negative, neutral, or positive using your trained Artificial Neural Network."
    )
    st.markdown("### How to use")
    st.markdown(
        "1. Enter or paste a tweet.\n"
        "2. Select **Analyze sentiment**.\n"
        "3. Review the predicted class and probability scores."
    )
    st.divider()
    st.markdown("### Model details")
    st.caption("Architecture: Embedding + Global Pooling + Dense ANN")
    st.caption("Output: 3-class softmax")
    st.caption("Input: raw tweet text")
    st.info("Place `model.keras` beside this file before deployment.")
    if st.button("Clear prediction history", use_container_width=True):
        st.session_state.history = []
        st.session_state.last_result = None
        st.rerun()

st.markdown("""
<div class="hero">
  <div class="hero-kicker">AI-powered text intelligence</div>
  <h1>Understand the feeling behind every tweet.</h1>
  <p>Analyze a single post, explore its class probabilities, and keep track of recent predictions.</p>
</div>
""", unsafe_allow_html=True)

try:
    model = load_model()
except Exception as exc:
    st.error("The model could not be loaded. Confirm that `model.keras` is in the same GitHub repository folder as this app.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

left, right = st.columns([1.55, 1], gap="large")
with left:
    st.markdown("### Tweet analyzer")
    sample = st.selectbox(
        "Try an example",
        [
            "Write your own tweet",
            "I absolutely love the new update, it made my day!",
            "This is the worst experience I have had in a long time.",
            "The announcement is scheduled for tomorrow.",
        ],
        label_visibility="collapsed",
    )
    default_text = "" if sample == "Write your own tweet" else sample
    tweet = st.text_area(
        "Tweet text",
        value=default_text,
        height=155,
        placeholder="Paste a tweet here...",
        max_chars=5000,
    )
    analyze = st.button("✦  Analyze sentiment", type="primary", use_container_width=True)

    if analyze:
        cleaned = tweet.strip()
        if not cleaned:
            st.warning("Please enter a tweet before running the analysis.")
        else:
            try:
                probs = predict_texts(model, [cleaned])[0]
                record_prediction(cleaned, probs)
                st.session_state.last_result = {"text": cleaned, "probs": probs.tolist()}
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

with right:
    st.markdown("### What you'll get")
    st.markdown("""
    <div class="result-card">
      <div class="metric-label">PREDICTION SNAPSHOT</div>
      <h3 style="margin:.25rem 0 .55rem 0;">Three-class sentiment</h3>
      <p class="small-muted">The model returns a probability for each sentiment class. The highest score becomes the predicted label.</p>
      <hr style="opacity:.18">
      <p>🔴 <b>Negative</b> &nbsp; 🟡 <b>Neutral</b> &nbsp; 🟢 <b>Positive</b></p>
      <p class="small-muted">Use the probability breakdown to understand how strongly the model favors each class.</p>
    </div>
    """, unsafe_allow_html=True)

result = st.session_state.last_result
if result:
    probs = np.asarray(result["probs"], dtype=float)
    idx = int(np.argmax(probs))
    label = CLASS_NAMES[idx]
    st.markdown("---")
    st.markdown("### Analysis result")
    a, b, c = st.columns(3)
    with a:
        st.markdown(f"""<div class="metric-card"><div class="metric-label">PREDICTED SENTIMENT</div>
        <div class="metric-value">{CLASS_EMOJI[label]} {label}</div></div>""", unsafe_allow_html=True)
    with b:
        st.markdown(f"""<div class="metric-card"><div class="metric-label">MODEL CONFIDENCE</div>
        <div class="metric-value">{probs[idx] * 100:.1f}%</div></div>""", unsafe_allow_html=True)
    with c:
        st.markdown(f"""<div class="metric-card"><div class="metric-label">CHARACTERS ANALYZED</div>
        <div class="metric-value">{len(result['text']):,}</div></div>""", unsafe_allow_html=True)

    chart_col, detail_col = st.columns([1.2, 1], gap="large")
    with chart_col:
        st.markdown("#### Class probability")
        probability_df = pd.DataFrame(
            {"Probability": probs},
            index=CLASS_NAMES,
        )
        st.bar_chart(probability_df, y="Probability", horizontal=True, height=220)
    with detail_col:
        st.markdown("#### Score breakdown")
        for name, score in zip(CLASS_NAMES, probs):
            st.write(f"{CLASS_EMOJI[name]} **{name}** — {score * 100:.2f}%")
            st.progress(float(np.clip(score, 0, 1)))
    with st.expander("View analyzed tweet"):
        st.write(result["text"])
    st.caption("Confidence is the model's predicted class probability, not a guarantee of correctness.")

st.markdown("---")
st.markdown("### Recent predictions")
if st.session_state.history:
    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df, use_container_width=True, hide_index=True)
    csv = history_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download history as CSV", csv, "sentiment_history.csv", "text/csv")
else:
    st.info("Your recent analyses will appear here after the first prediction.")

st.caption("Sentiment AI Studio • Built with Streamlit and TensorFlow")
