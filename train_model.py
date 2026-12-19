
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "spam.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"

FALLBACK_MESSAGES = [
    ("Win a free prize now", "spam"),
    ("Congratulations, you won a lottery", "spam"),
    ("Claim your free gift today", "spam"),
    ("Click here to get money", "spam"),
    ("Free offer limited time", "spam"),
    ("You have won a free mobile", "spam"),
    ("Get a cash reward now", "spam"),
    ("Urgent: claim your prize", "spam"),
    ("Your account has been suspended, verify now", "spam"),
    ("Limited-time deal: buy now", "spam"),
    ("Earn money from home instantly", "spam"),
    ("Reset your password through this link", "spam"),
    ("You are selected for a bonus", "spam"),
    ("Cheap loans approved immediately", "spam"),
    ("Meeting scheduled for tomorrow", "not spam"),
    ("Please send me the project report", "not spam"),
    ("Hello, how are you", "not spam"),
    ("Your assignment is completed", "not spam"),
    ("Please call me later", "not spam"),
    ("Thank you for your help", "not spam"),
    ("The meeting starts at 10 AM", "not spam"),
    ("I will send the documents today", "not spam"),
    ("Can we review the proposal on Monday", "not spam"),
    ("Your invoice is attached", "not spam"),
    ("Team lunch is at 1 PM", "not spam"),
    ("Please find the requested details below", "not spam"),
    ("The package arrived safely", "not spam"),
    ("Thanks for attending the interview", "not spam"),
]


def load_training_data():
    if DATA_PATH.exists() and DATA_PATH.stat().st_size > 0:
        data = pd.read_csv(DATA_PATH)
        if {"text", "label"}.issubset(data.columns):
            data = data.dropna(subset=["text", "label"])
            if not data.empty:
                return data["text"].astype(str).tolist(), data["label"].astype(str).tolist()
    return [text for text, _ in FALLBACK_MESSAGES], [label for _, label in FALLBACK_MESSAGES]


messages, labels = load_training_data()
vectorizer = TfidfVectorizer(stop_words="english")
features = vectorizer.fit_transform(messages)

model = MultinomialNB()
model.fit(features, labels)

with MODEL_PATH.open("wb") as model_file:
    pickle.dump(model, model_file)

with VECTORIZER_PATH.open("wb") as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print(f"Model trained with {len(messages)} messages.")
print(f"Saved model to {MODEL_PATH}")
print(f"Saved vectorizer to {VECTORIZER_PATH}")