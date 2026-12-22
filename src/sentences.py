"""Sentence-level analysis: classifies each part of a review and detects mixed sentiment.

A whole-review label can hide opinions such as "great taste but terrible packaging".
Splitting on sentence endings and contrast words exposes each opinion separately.
"""
import re
from dataclasses import dataclass

import pandas as pd

from src import config

# Split after . ! ? and before the contrast words but / however / although
SPLIT = re.compile(r"(?<=[.!?;])\s+|\s*,?\s+(?=\b(?:but|however|although|though)\b)", re.IGNORECASE)


@dataclass
class SegmentAnalysis:
    """Per-segment predictions, mixed flag and a one-line summary."""
    segments: pd.DataFrame
    mixed: bool
    summary: str


def split_segments(text):
    """Split a review into sentence or clause segments worth analysing."""
    parts = [p.strip(" ,;") for p in SPLIT.split(text) if p and p.strip(" ,;")]
    return [p for p in parts if len(p.split()) >= config.MIN_SEGMENT_WORDS]


def analyse_segments(predictor, text):
    """Classify each segment; a review is mixed if confident positive and negative parts both exist."""
    segments = split_segments(text)
    if len(segments) < 2:
        return SegmentAnalysis(pd.DataFrame(), False, "Single statement - no breakdown needed.")

    preds = predictor.predict_batch(segments)
    df = pd.concat([pd.DataFrame({"segment": segments}), preds[["prediction", "confidence", "uncertain"]]], axis=1)
    confident = set(df.loc[~df["uncertain"], "prediction"])
    mixed = {"positive", "negative"} <= confident

    counts = df["prediction"].value_counts()
    parts = ", ".join(f"{counts[label]} {label}" for label in config.LABELS if label in counts)
    summary = f"{len(df)} segments: {parts}." + (" Mixed sentiment detected." if mixed else "")
    return SegmentAnalysis(df, mixed, summary)
