"""Unit tests: evaluation against user-supplied labels."""
import pytest

from src.evaluation import evaluate_predictions, normalise_labels

pytestmark = pytest.mark.req("FR-07")


def test_normalise_text_labels_and_stars():
    values = ["Positive", "NEG", "neutral", 1, 3, "5", 4.0, None, "unknown", 9]
    assert list(normalise_labels(values)) == ["positive", "negative", "neutral", "negative", "neutral",
                                              "positive", "positive", None, None, None]


def test_evaluate_counts_unlabelled_rows():
    ev = evaluate_predictions(["positive", "negative", "???"], ["positive", "neutral", "positive"])
    assert ev["evaluated"] == 2 and ev["unlabelled"] == 1
    assert ev["accuracy"] == 0.5
    assert ev["confusion_matrix"].loc["true negative", "pred neutral"] == 1
    assert list(ev["per_class"].columns) == ["precision", "recall", "f1-score"]


def test_evaluate_without_usable_labels_raises():
    with pytest.raises(ValueError, match="No usable labels"):
        evaluate_predictions(["a", "b"], ["positive", "negative"])
