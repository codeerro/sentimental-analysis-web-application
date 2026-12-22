"""Model wrappers (Strategy pattern) and the prediction service (Facade)."""
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from src import config
from src.preprocessing import clean_for_classical


@dataclass
class PredictionResult:
    """Outcome of one prediction."""
    label: str
    confidence: float
    probabilities: dict
    uncertain: bool
    latency_ms: float = 0.0


def class_order(classes):
    """Column positions that put a model's classes into config.LABELS order."""
    names = [str(c).lower() for c in classes]
    return [names.index(label) for label in config.LABELS]


class SentimentModel(ABC):
    """Common interface so models can be swapped without changing the app."""

    name = "base"
    key = "base"

    @abstractmethod
    def predict_proba(self, texts):
        """Return an array of probabilities in config.LABELS order."""

    @abstractmethod
    def explain_parts(self):
        """Return (clean_function, vectorizer, classifier) used for explanations."""


class EnhancedModel(SentimentModel):
    """Retrained pipeline: text cleaning + TF-IDF + classifier in one file."""

    name = "Enhanced model"

    def __init__(self, pipeline):
        self.pipeline = joblib.load(pipeline)
        inner = self.pipeline.named_steps["model"]
        self.vectorizer = inner.named_steps["tfidf"]
        self.classifier = inner.named_steps["clf"]

    def predict_proba(self, texts):
        """Probabilities in config.LABELS order."""
        return self.pipeline.predict_proba(list(texts))[:, class_order(self.pipeline.classes_)]

    def explain_parts(self):
        """Parts needed by src.explain."""
        return clean_for_classical, self.vectorizer, self.classifier


class LegacyModel(SentimentModel):
    """Original repository model, kept for comparison."""

    name = "Original model"

    def __init__(self, model, vectorizer):
        self.classifier = joblib.load(model)
        self.vectorizer = joblib.load(vectorizer)

    def predict_proba(self, texts):
        """Probabilities in config.LABELS order."""
        probs = self.classifier.predict_proba(self.vectorizer.transform(list(texts)))
        return probs[:, class_order(self.classifier.classes_)]

    def explain_parts(self):
        """Parts needed by src.explain."""
        return (lambda text: text), self.vectorizer, self.classifier


def validate_text(text):
    """Return the stripped text, or raise ValueError if it is empty or too long."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter a review.")
    if len(text) > config.MAX_TEXT_CHARS:
        raise ValueError(f"Review is too long (maximum {config.MAX_TEXT_CHARS} characters).")
    return text.strip()


class SentimentPredictor:
    """Prediction service used by all app pages."""

    def __init__(self, model, threshold=config.UNCERTAIN_THRESHOLD):
        self.model = model
        self.threshold = threshold

    def predict(self, text):
        """Classify one review."""
        text = validate_text(text)
        clean = self.model.explain_parts()[0]
        if not clean(text).strip():
            raise ValueError("The review has no meaningful words to analyse.")
        start = time.perf_counter()
        probs = self.model.predict_proba([text])[0]
        latency = (time.perf_counter() - start) * 1000
        i = int(np.argmax(probs))
        return PredictionResult(
            label=config.LABELS[i],
            confidence=float(probs[i]),
            probabilities={label: float(p) for label, p in zip(config.LABELS, probs)},
            uncertain=bool(probs[i] < self.threshold),
            latency_ms=latency,
        )

    def predict_batch(self, texts):
        """Classify many reviews; returns one row per review."""
        probs = self.model.predict_proba(texts)
        out = pd.DataFrame(probs.round(4), columns=[f"prob_{label}" for label in config.LABELS])
        out.insert(0, "prediction", np.array(config.LABELS)[probs.argmax(axis=1)])
        out.insert(1, "confidence", probs.max(axis=1).round(4))
        out.insert(2, "uncertain", out["confidence"] < self.threshold)
        return out
