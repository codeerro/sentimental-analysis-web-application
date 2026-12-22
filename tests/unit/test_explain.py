"""Unit tests: word-level explanations for each supported classifier type."""
import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from src.explain import class_weights, explain
from tests.conftest import TINY_TRAIN

pytestmark = pytest.mark.req("FR-04")
TEXTS, LABELS = zip(*TINY_TRAIN)


@pytest.mark.parametrize("clf", [LogisticRegression(max_iter=500), ComplementNB(),
                                 CalibratedClassifierCV(LinearSVC(), cv=2)])
def test_class_weights_supported_models(clf):
    X = TfidfVectorizer().fit_transform(TEXTS)
    weights = class_weights(clf.fit(X, LABELS))
    assert weights.shape == (3, X.shape[1])


def test_class_weights_unsupported_model_returns_none():
    X = TfidfVectorizer().fit_transform(TEXTS)
    assert class_weights(RandomForestClassifier(n_estimators=5).fit(X, LABELS)) is None


def test_explanation_ranks_sentiment_words(tiny_predictor):
    words = explain(tiny_predictor.model, "excellent tea, love it", "positive")
    assert list(words.columns) == ["word", "contribution"]
    assert {"excellent", "love"} & set(words["word"].head(3))
    assert words["contribution"].abs().is_monotonic_decreasing


def test_explanation_respects_top_n(tiny_predictor):
    assert len(explain(tiny_predictor.model, "great tasty love excellent wonderful happy", "positive", top_n=2)) == 2


def test_unknown_words_give_empty_explanation(tiny_predictor):
    assert explain(tiny_predictor.model, "zzzz qqqq", "neutral").empty


def test_explanation_sign_flips_for_other_class(tiny_predictor):
    pos = explain(tiny_predictor.model, "love it", "positive").set_index("word")["contribution"]
    neg = explain(tiny_predictor.model, "love it", "negative").set_index("word")["contribution"]
    assert np.sign(pos["love"]) == 1 and np.sign(neg["love"]) == -1


def test_highlight_colours_words_by_direction(tiny_predictor):
    from src.explain import highlight
    out = highlight(tiny_predictor.model, "love it but awful smell", "positive")
    assert out.startswith('<div') and "love" in out and "awful" in out
    assert "rgba(46,139,87" in out and "rgba(205,92,92" in out   # green and red both present


def test_highlight_escapes_html(tiny_predictor):
    from src.explain import highlight
    out = highlight(tiny_predictor.model, "<b>love</b> it", "positive")
    assert "<b>" not in out and "&lt;b&gt;" in out


def test_highlight_keeps_unknown_text_plain(tiny_predictor):
    from src.explain import highlight
    assert "span" not in highlight(tiny_predictor.model, "zzzz qqqq", "neutral")
