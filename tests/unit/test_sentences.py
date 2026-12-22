"""Unit tests: sentence-level analysis and mixed-sentiment detection."""
import pytest

from src.predictor import SentimentPredictor
from src.sentences import analyse_segments, split_segments

pytestmark = pytest.mark.req("FR-05")


@pytest.mark.parametrize("text, expected", [
    ("Love it! Best tea ever.", ["Love it!", "Best tea ever."]),
    ("Great taste but terrible packaging", ["Great taste", "but terrible packaging"]),
    ("Strong coffee, however it arrived late", ["Strong coffee", "however it arrived late"]),
    ("Good.", []),
])
def test_split_segments(text, expected):
    assert split_segments(text) == expected


def test_single_statement_has_no_breakdown(tiny_predictor):
    result = analyse_segments(tiny_predictor, "excellent tea love it")
    assert result.segments.empty and not result.mixed


def test_mixed_review_is_detected(tiny_predictor):
    # The tiny test model is not very confident, so use a low threshold here
    predictor = SentimentPredictor(tiny_predictor.model, threshold=0.4)
    result = analyse_segments(predictor, "Excellent flavour, love this tea. Terrible awful smell, never again.")
    assert len(result.segments) == 2
    assert result.mixed
    assert "Mixed sentiment" in result.summary


def test_consistent_review_is_not_mixed(tiny_predictor):
    result = analyse_segments(tiny_predictor, "Love this tea. Excellent flavour, very happy.")
    assert not result.mixed


def test_uncertain_segments_do_not_count_as_mixed(tiny_predictor):
    predictor = SentimentPredictor(tiny_predictor.model, threshold=0.99)
    assert not analyse_segments(predictor, "Excellent flavour, love this tea. Terrible awful smell.").mixed
