"""
generate_dataset.py
-------------------
Generates a synthetic but realistic-looking labeled movie review dataset
for sentiment analysis (positive / negative).

Why synthetic? So the project is fully self-contained and doesn't depend
on downloading external datasets. The sentence-template + slot-filling
approach still produces varied, semantically meaningful text that is
good enough to learn real NLP concepts (TF-IDF, classification, etc.)
"""

import csv
import random

random.seed(42)

# ---- Building blocks -------------------------------------------------

subjects = [
    "The movie", "This film", "The story", "The plot", "The acting",
    "The direction", "The cinematography", "The soundtrack", "The screenplay",
    "The pacing", "The dialogue", "The ending", "The lead actor",
    "The supporting cast", "The visual effects", "The character development",
]

positive_predicates = [
    "was absolutely brilliant and kept me hooked from start to finish",
    "exceeded all my expectations with its clever writing",
    "was a masterpiece of modern storytelling",
    "had me laughing and crying in equal measure",
    "was beautifully shot and emotionally powerful",
    "was one of the best I have seen this year",
    "felt fresh, original, and deeply moving",
    "was engaging, well paced, and thoroughly enjoyable",
    "showcased incredible talent and genuine passion",
    "left me wanting to watch it again immediately",
    "was a delightful surprise packed with heart",
    "was thrilling, smart, and beautifully executed",
    "captured the essence of the book perfectly",
    "was a triumph, easily worth the ticket price",
    "was charming, witty, and surprisingly touching",
]

negative_predicates = [
    "was a complete waste of time",
    "felt dull, predictable, and poorly written",
    "was a huge disappointment given the hype",
    "dragged on forever with no real payoff",
    "was clichéd and lacked any originality",
    "was so boring I almost fell asleep",
    "failed to deliver on its promising premise",
    "was poorly acted and badly directed",
    "made no sense and felt rushed",
    "was forgettable and painfully mediocre",
    "was a mess from beginning to end",
    "wasted a great cast on a terrible script",
    "was overhyped and underwhelming",
    "left me confused and unsatisfied",
    "was tedious, flat, and emotionally hollow",
]

connectors = [
    "", " Honestly,", " In my opinion,", " Overall,", " To be fair,",
    " Frankly,", " Without a doubt,", " Sadly," , " Surprisingly,",
]

extra_positive = [
    "I would definitely recommend it to friends.",
    "Ten out of ten, would watch again.",
    "This is a must-watch for any fan of the genre.",
    "The chemistry between the leads was fantastic.",
    "It restored my faith in modern cinema.",
    "",
    "",
]

extra_negative = [
    "I would not recommend wasting your money on this.",
    "Save your time and skip this one.",
    "I regret watching this till the end.",
    "The trailer was far better than the actual film.",
    "It's a shame such a talented cast was wasted.",
    "",
    "",
]


def make_review(sentiment: str) -> str:
    subj = random.choice(subjects)
    conn = random.choice(connectors)
    if sentiment == "positive":
        pred = random.choice(positive_predicates)
        extra = random.choice(extra_positive)
    else:
        pred = random.choice(negative_predicates)
        extra = random.choice(extra_negative)

    sentence = f"{conn} {subj} {pred}.".strip()
    sentence = sentence[0].upper() + sentence[1:]
    if extra:
        sentence += " " + extra

    # occasionally combine two clauses for more variety/length
    if random.random() < 0.4:
        subj2 = random.choice(subjects)
        if sentiment == "positive":
            pred2 = random.choice(positive_predicates)
        else:
            pred2 = random.choice(negative_predicates)
        sentence += f" {subj2} {pred2}."

    return sentence


def generate_dataset(n_per_class: int = 200):
    rows = []
    for _ in range(n_per_class):
        rows.append((make_review("positive"), "positive"))
    for _ in range(n_per_class):
        rows.append((make_review("negative"), "negative"))
    random.shuffle(rows)
    return rows


if __name__ == "__main__":
    rows = generate_dataset(n_per_class=200)
    out_path = r"C:\Users\AdityaNew\Downloads\sentiment_nlp_project (1)\sentiment_project\data\reviews.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["review", "sentiment"])
        writer.writerows(rows)
    print(f"Generated {len(rows)} reviews -> {out_path}")
