"""
app.py
------
A small Streamlit UI around the trained sentiment pipeline.

Run:
    streamlit run src/app.py

(Run this command from the project root, i.e. `sentiment_project/`,
 so the relative model/data paths resolve correctly.)
"""

import streamlit as st
import joblib
import pandas as pd
import os

from preprocess import preprocess

MODEL_PATH = r"C:\Users\AdityaNew\Downloads\sentiment_nlp_project (1)\sentiment_project\models\sentiment_pipeline.joblib"

st.set_page_config(
    page_title="Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def predict(text: str, model):
    cleaned = preprocess(text)
    pred = model.predict([cleaned])[0]
    proba = model.predict_proba([cleaned])[0]
    confidence = dict(zip(model.classes_, proba))
    return cleaned, pred, confidence


st.title("🎬 Movie Review Sentiment Analyzer")
st.write(
    "Classic NLP pipeline — TF-IDF + Logistic Regression — trained on a "
    "locally generated dataset of movie reviews. Type a review below."
)

model = load_model()

if model is None:
    st.error(
        "No trained model found at `models/sentiment_pipeline.joblib`. "
        "Run `python src/train.py` from the project root first, then "
        "restart this app."
    )
    st.stop()

# ---- Single prediction -------------------------------------------------

text = st.text_area(
    "Enter a movie review",
    placeholder="e.g. The acting was wooden and the plot made no sense...",
    height=120,
)

if st.button("Analyze sentiment", type="primary"):
    if not text.strip():
        st.warning("Please enter some review text first.")
    else:
        cleaned, pred, confidence = predict(text, model)

        if pred == "positive":
            st.success(f"Prediction: **{pred.upper()}** 🎉")
        else:
            st.error(f"Prediction: **{pred.upper()}** 👎")

        col1, col2 = st.columns(2)
        col1.metric("Positive confidence", f"{confidence.get('positive', 0):.1%}")
        col2.metric("Negative confidence", f"{confidence.get('negative', 0):.1%}")

        with st.expander("See preprocessed text (what the model actually sees)"):
            st.code(cleaned or "(empty after cleaning)")

st.divider()

# ---- Dataset explorer ---------------------------------------------------
DATA_PATH=r"C:\Users\AdityaNew\Downloads\sentiment_nlp_project (1)\sentiment_project\data\reviews.csv"
with st.expander("🔎 Explore the training dataset"):
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        st.write(f"{len(df)} labeled reviews total.")
        st.bar_chart(df["sentiment"].value_counts())
        st.dataframe(df.sample(min(10, len(df)), random_state=1), use_container_width=True)
    else:
        st.info("Dataset file not found at `data/reviews.csv`.")

st.caption(
    "Model: TF-IDF (unigrams + bigrams) → Logistic Regression. "
    "See `src/train.py` and `src/preprocess.py` for the full pipeline."
)
