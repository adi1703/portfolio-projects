"""
predict.py
----------
Loads the trained pipeline and predicts sentiment for new review text.

Usage:
    python src/predict.py "The movie was surprisingly wonderful!"

    # or interactive mode (no arguments):
    python src/predict.py
"""

import sys
import joblib
from preprocess import preprocess

MODEL_PATH = r"C:\Users\AdityaNew\Downloads\sentiment_nlp_project (1)\sentiment_project\models\sentiment_pipeline.joblib"
def load_model(path: str = MODEL_PATH):
    return joblib.load(path)


def predict_sentiment(text: str, model) -> dict:
    cleaned = preprocess(text)
    pred = model.predict([cleaned])[0]
    proba = model.predict_proba([cleaned])[0]
    classes = model.classes_
    confidence = dict(zip(classes, proba))
    return {
        "text": text,
        "cleaned": cleaned,
        "prediction": pred,
        "confidence": confidence,
    }


def print_result(result: dict):
    print(f"\nReview     : {result['text']}")
    print(f"Cleaned    : {result['cleaned']}")
    print(f"Prediction : {result['prediction'].upper()}")
    conf_str = ", ".join(f"{k}={v:.2f}" for k, v in result["confidence"].items())
    print(f"Confidence : {conf_str}")


def main():
    model = load_model()

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        print_result(predict_sentiment(text, model))
        return

    print("Interactive sentiment predictor. Type 'quit' to exit.")
    while True:
        text = input("\nEnter a movie review: ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        print_result(predict_sentiment(text, model))


if __name__ == "__main__":
    main()
