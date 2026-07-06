"""
train.py
--------
Loads the dataset, preprocesses text, builds a TF-IDF + Logistic
Regression pipeline, trains it, evaluates it, and saves the trained
pipeline (vectorizer + model together) to disk with joblib.

Run:
    python src/train.py
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

from preprocess import preprocess

DATA_PATH = r"C:\Users\AdityaNew\Downloads\sentiment_nlp_project (1)\sentiment_project\data\reviews.csv"
MODEL_PATH = r"C:\Users\AdityaNew\Downloads\sentiment_nlp_project (1)\sentiment_project\models\sentiment_pipeline.joblib"


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["clean_review"] = df["review"].apply(preprocess)
    return df


def build_pipeline() -> Pipeline:
    """TF-IDF vectorizer + Logistic Regression, wrapped in one Pipeline
    object so vectorizer and model are always saved/loaded together."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),   # unigrams + bigrams
            min_df=2,             # ignore ultra-rare terms
            max_df=0.9,           # ignore near-universal terms
        )),
        ("clf", LogisticRegression(max_iter=1000, C=1.0)),
    ])


def train_and_evaluate():
    df = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"], df["sentiment"],
        test_size=0.2, random_state=42, stratify=df["sentiment"]
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted"
    )

    print("=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)
    print(f"Accuracy : {acc:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall   : {recall:.3f}")
    print(f"F1-score : {f1:.3f}")
    print("\nConfusion matrix (rows=true, cols=pred):")
    labels = sorted(df["sentiment"].unique())
    print(labels)
    print(confusion_matrix(y_test, y_pred, labels=labels))
    print("\nFull classification report:")
    print(classification_report(y_test, y_pred))

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nSaved trained pipeline -> {MODEL_PATH}")

    return pipeline


if __name__ == "__main__":
    train_and_evaluate()
