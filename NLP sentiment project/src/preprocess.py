"""
preprocess.py
-------------
Text cleaning and normalization utilities shared by training and
prediction. Keeping this in one place means train.py and predict.py
never get out of sync on how text is cleaned.
"""

import re
import string

# A small hand-written stopword list so the project has zero external
# downloads (no nltk.download(...) needed). Feel free to extend it.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "and", "or", "but", "if", "then", "so", "of", "in", "on", "at", "to",
    "for", "with", "about", "as", "by", "this", "that", "these", "those",
    "it", "its", "i", "you", "he", "she", "we", "they", "them", "his",
    "her", "their", "our", "my", "your", "not", "no", "do", "does", "did",
    "have", "has", "had", "will", "would", "can", "could", "should",
    "just", "very", "s", "t",
}


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # urls
    text = re.sub(r"[0-9]+", " ", text)                   # numbers
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return text.split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def preprocess(text: str) -> str:
    """Full pipeline: clean -> tokenize -> remove stopwords -> rejoin.

    Returns a cleaned string (TfidfVectorizer expects strings, not lists).
    """
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    return " ".join(tokens)


if __name__ == "__main__":
    sample = "This Movie was ABSOLUTELY brilliant!! 10/10, would watch again :)"
    print("Original :", sample)
    print("Processed:", preprocess(sample))
