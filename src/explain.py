"""Word-level explanations for linear TF-IDF models."""
import html
import re

import numpy as np
import pandas as pd

from src import config
from src.predictor import class_order


def class_weights(classifier):
    """Weight matrix (classes x features) in config.LABELS order, or None if unsupported."""
    if hasattr(classifier, "coef_"):                      # Logistic Regression
        weights = classifier.coef_
    elif hasattr(classifier, "calibrated_classifiers_"):  # calibrated Linear SVM
        weights = np.mean([c.estimator.coef_ for c in classifier.calibrated_classifiers_], axis=0)
    elif hasattr(classifier, "feature_log_prob_"):        # Naive Bayes
        weights = classifier.feature_log_prob_
    else:
        return None
    if weights.shape[0] != len(config.LABELS):
        return None
    return weights[class_order(classifier.classes_)]


def explain(model, text, label, top_n=8):
    """Top words pushing the review towards (positive value) or away from (negative value) the label."""
    clean, vectorizer, classifier = model.explain_parts()
    weights = class_weights(classifier)
    if weights is None:
        return None

    x = vectorizer.transform([clean(text)])
    if x.nnz == 0:
        return pd.DataFrame(columns=["word", "contribution"])

    idx, tfidf = x.indices, x.data
    # Support for each class relative to the average class
    relative = weights[:, idx] - weights[:, idx].mean(axis=0)
    contribution = tfidf * relative[config.LABELS.index(label)]

    df = pd.DataFrame({"word": vectorizer.get_feature_names_out()[idx], "contribution": contribution})
    order = df["contribution"].abs().sort_values(ascending=False).index
    return df.loc[order].head(top_n).reset_index(drop=True)


def highlight(model, text, label):
    """Return the review as HTML, each known word shaded by its support for (green) or against (red) the label."""
    clean, vectorizer, classifier = model.explain_parts()
    weights = class_weights(classifier)
    if weights is None:
        return None
    row = (weights - weights.mean(axis=0))[config.LABELS.index(label)]
    analyse, vocab = vectorizer.build_analyzer(), vectorizer.vocabulary_

    scored = []
    for token in re.split(r"(\s+)", text):
        features = [f for f in analyse(clean(token)) if f in vocab] if token.strip() else []
        scored.append((token, float(row[vocab[features[0]]]) if features else 0.0))
    peak = max((abs(v) for _, v in scored), default=0.0) or 1.0

    spans = []
    for token, value in scored:
        if value == 0.0:
            spans.append(html.escape(token))
            continue
        rgb = "46,139,87" if value > 0 else "205,92,92"
        alpha = 0.15 + 0.6 * abs(value) / peak
        spans.append(f'<span style="background-color:rgba({rgb},{alpha:.2f});border-radius:3px;padding:0 2px">'
                     f'{html.escape(token)}</span>')
    return '<div style="line-height:2">' + "".join(spans) + "</div>"
