
import pickle
from pathlib import Path

import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"


@st.cache_resource
def load_classifier():
    if MODEL_PATH.stat().st_size == 0 or VECTORIZER_PATH.stat().st_size == 0:
        raise RuntimeError("Model files are missing or empty. Run train_model.py first.")

    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)
    with VECTORIZER_PATH.open("rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
    return model, vectorizer


st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="📧",
    layout="centered",
)

st.title("📧 Email Spam Classifier")
st.write("Check whether an email message is spam or not spam.")

try:
    model, vectorizer = load_classifier()

    email = st.text_area(
        "Enter your email message",
        height=180,
        placeholder="Paste an email subject or message here...",
    )

    col1, col2 = st.columns(2)
    with col1:
        checked = st.button("Check Email", type="primary", use_container_width=True)
    with col2:
        cleared = st.button("Clear", use_container_width=True)

    if cleared:
        st.rerun()

    if checked:
        if email.strip():
            features = vectorizer.transform([email])
            prediction = model.predict(features)[0]
            confidence = max(model.predict_proba(features)[0]) * 100

            if prediction.lower() == "spam":
                st.error(f"⚠️ This is likely SPAM ({confidence:.1f}% confidence)")
            else:
                st.success(f"✅ This is likely NOT SPAM ({confidence:.1f}% confidence)")
        else:
            st.warning("Please enter an email message.")
except (FileNotFoundError, RuntimeError, pickle.UnpicklingError, EOFError) as exc:
    st.error(f"Classifier could not be loaded: {exc}")