"""Evaluate predictions against user-supplied labels (e.g. an uploaded, labelled CSV)."""
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src import config

TEXT_LABELS = {"neg": "negative", "negative": "negative", "neu": "neutral", "neutral": "neutral",
               "pos": "positive", "positive": "positive"}
STAR_LABELS = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}


def normalise_labels(values):
    """Map text labels (any case) or 1-5 star ratings to negative / neutral / positive."""
    out = []
    for v in values:
        if pd.isna(v):
            out.append(None)
            continue
        key = str(v).strip().lower()
        try:
            out.append(STAR_LABELS.get(int(float(key))))
        except ValueError:
            out.append(TEXT_LABELS.get(key))
    return pd.Series(out, dtype=object)


def evaluate_predictions(y_true_raw, y_pred):
    """Return metrics on rows whose label could be understood; unknown labels are counted, not guessed."""
    y_true = normalise_labels(y_true_raw).reset_index(drop=True)
    y_pred = pd.Series(list(y_pred), dtype=object)
    known = y_true.notna()
    if not known.any():
        raise ValueError("No usable labels found. Use negative/neutral/positive or 1-5 star ratings.")
    yt, yp = y_true[known], y_pred[known]
    report = classification_report(yt, yp, labels=config.LABELS, output_dict=True, zero_division=0)
    return {"evaluated": int(known.sum()), "unlabelled": int((~known).sum()),
            "accuracy": accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, labels=config.LABELS, average="macro", zero_division=0),
            "per_class": pd.DataFrame(report).loc[["precision", "recall", "f1-score"], config.LABELS].T.round(3),
            "confusion_matrix": pd.DataFrame(confusion_matrix(yt, yp, labels=config.LABELS),
                                             index=[f"true {lab}" for lab in config.LABELS],
                                             columns=[f"pred {lab}" for lab in config.LABELS])}
