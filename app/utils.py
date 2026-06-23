import re
import pickle
from pathlib import Path

import streamlit as st
from scipy.sparse import hstack, csr_matrix
import torch

from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification
)

MODEL_DIR = Path(__file__).parent.parent / "models"
with open(MODEL_DIR / "logistic_regression.pkl", "rb") as f:
    lr_model = pickle.load(f)

print("LR Classes:", lr_model.classes_)

STOPWORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
    'is', 'are', 'was', 'were', 'be', 'been', 'has', 'have', 'had', 'that', 'this',
    'it', 'its', 'by', 'from', 'as', 'not', 'he', 'she', 'they', 'we', 'i', 'you',
    'said', 'will', 'would', 'could', 'should', 's', 't', 're', 'll', 've', 'd'
}

FEATURE_COLS = [
    'title_len', 'text_len', 'uppercase_ratio',
    'exclamation_count', 'question_count', 'caps_words', 'has_reuters'
]


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/HTML/emails/special chars. Same as notebook 02."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def remove_stopwords(text: str) -> str:
    return ' '.join(w for w in text.split() if w not in STOPWORDS)


def engineer_features(title: str, text: str) -> dict:
    """Handcrafted linguistic features, computed on RAW (uncleaned) text
    so casing/punctuation signal is preserved — same as notebook 02."""
    title = title or ""
    text = text or ""
    return {
        'title_len': len(title.split()),
        'text_len': len(text.split()),
        'uppercase_ratio': sum(1 for c in text if c.isupper()) / max(len(text), 1),
        'exclamation_count': text.count('!'),
        'question_count': text.count('?'),
        'caps_words': sum(1 for w in text.split() if w.isupper() and len(w) > 2),
        'has_reuters': int('reuters' in text.lower()),
    }


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    """Loaded once per Streamlit session and cached."""
    with open(MODEL_DIR / "tfidf_vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open(MODEL_DIR / "logistic_regression.pkl", "rb") as f:
        lr_model = pickle.load(f)
    with open(MODEL_DIR / "xgboost_model.pkl", "rb") as f:
        xgb_model = pickle.load(f)
    return tfidf, lr_model, xgb_model

@st.cache_resource(show_spinner="Loading BERT...")
def load_bert():

    model_path = MODEL_DIR / "bert_final"

    tokenizer = BertTokenizerFast.from_pretrained(
        model_path
    )

    model = BertForSequenceClassification.from_pretrained(
        model_path
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


def predict_article(title, text, tfidf, lr_model, xgb_model, model_choice="Logistic Regression"):
    """
    Returns: (label: 'FAKE'|'REAL', confidence: float 0-100,
              clean_nostop: str, feats: dict)
    """
    combined_raw = f"{title} {text}"
    clean = clean_text(combined_raw)
    clean_nostop = remove_stopwords(clean)

    X_tfidf = tfidf.transform([clean_nostop])
    feats = engineer_features(title, text)

    if model_choice == "Logistic Regression":
        model = lr_model
        X = X_tfidf
    else:  # XGBoost — needs TF-IDF + handcrafted features, same order as training
        feat_vec = csr_matrix([[feats[c] for c in FEATURE_COLS]])
        X = hstack([X_tfidf, feat_vec])
        model = xgb_model

    pred = int(model.predict(X)[0])
    prob = model.predict_proba(X)[0]
    confidence = float(prob[pred] * 100)
    label = "FAKE" if pred == 1 else "REAL"

    return label, confidence, clean_nostop, feats


def explain_prediction(clean_nostop: str, tfidf, lr_model, top_n=10):
    """
    Fast, instance-level explanation using the Logistic Regression
    coefficients directly (no LIME sampling needed -> instant in the UI).
    Returns list of (word, signed_contribution) sorted by magnitude.
    """
    vec = tfidf.transform([clean_nostop])
    coefs = lr_model.coef_[0]
    feature_names = tfidf.get_feature_names_out()

    indices = vec.nonzero()[1]
    contributions = [
        (feature_names[i], float(vec[0, i] * coefs[i]))
        for i in indices
    ]
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return contributions[:top_n]

def predict_article_bert(
    title,
    text,
    tokenizer,
    model,
    device,
    max_len=256
):

    article = f"{title} {text}"

    enc = tokenizer(
        article,
        truncation=True,
        padding='max_length',
        max_length=max_len,
        return_tensors='pt'
    )

    enc = {
        k: v.to(device)
        for k, v in enc.items()
    }

    with torch.no_grad():

        outputs = model(**enc)

        probs = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

    pred = torch.argmax(probs).item()

    confidence = float(
        probs[pred].item() * 100
    )

    label = "FAKE" if pred == 1 else "REAL"

    return label, confidence