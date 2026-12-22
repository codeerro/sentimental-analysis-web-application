"""Text cleaning shared by model training and the Streamlit app."""
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin

for pkg in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

# Negation and contrast words carry sentiment, so they are not removed
KEEP = {"not", "no", "nor", "never", "but", "however", "very", "too", "only", "against"}
STOP = set(stopwords.words("english")) - KEEP
LEMMA = WordNetLemmatizer()

HTML = re.compile(r"<[^>]+>")
URL = re.compile(r"http\S+|www\.\S+")
ENTITY = re.compile(r"&\w+;")
NEGATION = re.compile(r"n't\b")
NON_ALPHA = re.compile(r"[^a-z\s]")


def clean_for_transformer(text):
    """Light cleaning for DistilBERT: remove markup only, keep full sentences."""
    text = HTML.sub(" ", str(text))
    text = URL.sub(" ", text)
    text = ENTITY.sub(" ", text)
    return " ".join(text.split())


def clean_for_classical(text):
    """Full cleaning for TF-IDF models."""
    text = clean_for_transformer(text).lower()
    text = NEGATION.sub(" not", text)
    text = NON_ALPHA.sub(" ", text)
    tokens = [LEMMA.lemmatize(t) for t in text.split() if t not in STOP and len(t) > 1]
    return " ".join(tokens)


class TextCleaner(BaseEstimator, TransformerMixin):
    """Pipeline step so the saved model accepts raw text."""

    def fit(self, X, y=None):
        """Nothing to learn; returns self."""
        return self

    def transform(self, X):
        """Clean each text."""
        return [clean_for_classical(t) for t in X]
