# Movie Review Sentiment Analysis (NLP, medium level)

A self-contained NLP project that classifies movie reviews as **positive**
or **negative**. Built with classic (non-deep-learning) NLP so every step
is transparent and easy to learn from: text cleaning -> TF-IDF features ->
Logistic Regression -> evaluation -> a CLI you can chat with.

No internet downloads required (dataset is generated locally, model is
scikit-learn only).

## Project structure

```
sentiment_project/
├── data/
│   └── reviews.csv            # generated labeled dataset (400 reviews)
├── models/
│   └── sentiment_pipeline.joblib  # trained model (vectorizer + classifier)
├── src/
│   ├── generate_dataset.py    # builds the synthetic dataset
│   ├── preprocess.py          # text cleaning / tokenizing / stopwords
│   ├── train.py                # trains + evaluates + saves the model
│   ├── predict.py              # CLI to classify new review text
│   └── app.py                  # Streamlit web UI for the same model
├── requirements.txt
└── README.md
```

## Concepts this project covers

1. **Text preprocessing** — lowercasing, punctuation/number stripping,
   tokenization, stopword removal (`src/preprocess.py`).
2. **Feature engineering with TF-IDF** — turning text into numeric
   vectors using unigrams + bigrams (`TfidfVectorizer`).
3. **A classic ML classifier** — Logistic Regression trained on those
   TF-IDF vectors.
4. **Pipelines** — chaining the vectorizer and classifier into a single
   `sklearn.pipeline.Pipeline` object so they're always saved/loaded
   together (no train/inference mismatch).
5. **Evaluation** — accuracy, precision, recall, F1, and a confusion
   matrix, using a held-out test split.
6. **Model persistence** — saving/loading with `joblib`.
7. **A simple CLI** for interactive predictions.

## Setup

```bash
cd sentiment_project
pip install -r requirements.txt
```

## Usage

```bash
# 1. (Optional) Regenerate the dataset — a model is already trained,
#    but you can rebuild everything from scratch:
python src/generate_dataset.py

# 2. Train the model (prints accuracy/precision/recall/F1 + confusion matrix)
python src/train.py

# 3. Predict sentiment for your own text
python src/predict.py "This was a stunning piece of storytelling"

# or run interactively:
python src/predict.py
```

## Web UI (Streamlit)

There's also a small Streamlit app around the same trained model:

```bash
streamlit run src/app.py
```

Run this from the project root (`sentiment_project/`) so it can find
`models/sentiment_pipeline.joblib` and `data/reviews.csv`. It opens in
your browser at `http://localhost:8501` and lets you:

- Type in a review and see the predicted sentiment + confidence scores
- Expand a panel to see exactly what text the model saw after cleaning
- Explore the training dataset (class balance chart + sample rows)

If you see an error about a missing model, just run `python src/train.py`
once first, then restart the app.

## A note on the dataset (important — good discussion topic!)

The dataset is **synthetically generated** from sentence templates
(see `src/generate_dataset.py`) rather than scraped from a real source.
This keeps the project dependency-free and instantly runnable, but it
also means the model reaches ~100% test accuracy quickly — mostly
because train/test share the same limited vocabulary of templates.

This is actually a great thing to dig into and ask Claude about, e.g.:
- "Why is my model getting 100% accuracy — is that a red flag?"
- "How would this change with a real dataset like IMDB?"
- "What is overfitting and how would I detect it here?"
- "How do I make the synthetic dataset harder/more realistic?"

## Ideas to extend this project (good follow-up learning exercises)

- Swap Logistic Regression for `MultinomialNB` or `LinearSVC` and compare.
- Add n-gram range experiments (unigrams only vs. unigrams+bigrams+trigrams).
- Add k-fold cross-validation instead of a single train/test split.
- Try word embeddings (e.g. average word2vec/GloVe vectors) instead of TF-IDF.
- Add a simple Flask/FastAPI endpoint around `predict.py`.
- Introduce a "neutral" third class for a harder multi-class problem.

## Suggested way to learn this with Claude

Open the files in order (`preprocess.py` -> `train.py` -> `predict.py`)
and ask Claude things like:
- "Walk me through what TF-IDF is doing in `train.py`."
- "Why do we fit the vectorizer only on training data?"
- "Explain the confusion matrix output line by line."
- "How would I add cross-validation to `train.py`?"
