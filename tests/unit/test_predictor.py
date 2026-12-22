"""Unit tests: prediction service (uses a small model trained in the fixture)."""
import pytest

from src import config
from src.predictor import PredictionResult, SentimentPredictor, class_order, validate_text


@pytest.mark.req("FR-01")
def test_predict_returns_label_and_probabilities(tiny_predictor):
    result = tiny_predictor.predict("excellent tea, love it")
    assert isinstance(result, PredictionResult)
    assert result.label == "positive"
    assert set(result.probabilities) == set(config.LABELS)
    assert sum(result.probabilities.values()) == pytest.approx(1.0)
    assert result.confidence == max(result.probabilities.values())
    assert result.latency_ms >= 0


@pytest.mark.req("FR-01")
def test_class_order_maps_any_case_to_label_order():
    assert class_order(["Positive", "Negative", "Neutral"]) == [1, 2, 0]


@pytest.mark.req("FR-02", "NFR-06")
@pytest.mark.parametrize("bad, message", [("", "Please enter"), ("   ", "Please enter"), (None, "Please enter"),
                                          ("x" * (config.MAX_TEXT_CHARS + 1), "too long")])
def test_invalid_text_is_rejected(bad, message):
    with pytest.raises(ValueError, match=message):
        validate_text(bad)


@pytest.mark.req("FR-02")
def test_text_without_meaningful_words_is_rejected(tiny_predictor):
    with pytest.raises(ValueError, match="no meaningful words"):
        tiny_predictor.predict("the and of it !!!")


@pytest.mark.req("FR-03")
def test_uncertain_flag_follows_threshold(tiny_pipeline_path):
    from src.predictor import EnhancedModel
    model = EnhancedModel(tiny_pipeline_path)
    strict = SentimentPredictor(model, threshold=1.01).predict("excellent tea, love it")
    relaxed = SentimentPredictor(model, threshold=0.0).predict("excellent tea, love it")
    assert strict.uncertain and not relaxed.uncertain


@pytest.mark.req("FR-06")
def test_predict_batch_columns_and_shape(tiny_predictor):
    out = tiny_predictor.predict_batch(["love it", "awful", "okay average"])
    assert list(out.columns) == ["prediction", "confidence", "uncertain",
                                 "prob_negative", "prob_neutral", "prob_positive"]
    assert len(out) == 3
    assert out["prediction"].isin(config.LABELS).all()
