"""Unit tests: privacy-preserving prediction log and summary statistics."""
import pandas as pd
import pytest

from src.monitoring import PredictionLogger, summarise, text_fingerprint
from src.predictor import PredictionResult

SECRET = "My name is Jane Doe and this tea was awful"


def result(label="negative", conf=0.9):
    return PredictionResult(label, conf, {"negative": conf, "neutral": 0.05, "positive": 0.05}, conf < 0.5, 2.5)


@pytest.fixture
def logger(tmp_path):
    return PredictionLogger(path=tmp_path / "logs" / "predictions.jsonl", enabled=True)


@pytest.mark.req("FR-11")
def test_log_and_load_single_prediction(logger):
    logger.log_prediction("enhanced", SECRET, result())
    df = logger.load()
    assert len(df) == 1
    row = df.iloc[0]
    assert row["label"] == "negative" and row["model"] == "enhanced" and row["source"] == "single"
    assert row["text_length"] == len(SECRET) and row["text_hash"] == text_fingerprint(SECRET)


@pytest.mark.req("NFR-05")
def test_review_text_is_never_written(logger):
    logger.log_prediction("enhanced", SECRET, result())
    content = logger.path.read_text()
    assert "Jane" not in content and "awful" not in content


@pytest.mark.req("FR-11")
def test_log_batch_writes_one_row_per_review(logger):
    preds = pd.DataFrame({"prediction": ["positive", "negative"], "confidence": [0.9, 0.4],
                          "uncertain": [False, True]})
    logger.log_batch("legacy", ["good", "bad"], preds, total_ms=10)
    df = logger.load()
    assert len(df) == 2 and set(df["source"]) == {"batch"}
    assert df["latency_ms"].tolist() == [5.0, 5.0]


@pytest.mark.req("FR-11")
def test_disabled_logger_writes_nothing(tmp_path):
    off = PredictionLogger(path=tmp_path / "p.jsonl", enabled=False)
    off.log_prediction("enhanced", "text", result())
    assert not off.path.exists() and off.load().empty


@pytest.mark.req("FR-11")
def test_summarise(logger):
    for label, conf in [("negative", 0.9), ("positive", 0.3), ("positive", 0.8)]:
        logger.log_prediction("enhanced", "text", result(label, conf))
    stats = summarise(logger.load())
    assert stats["predictions"] == 3
    assert stats["uncertain_rate"] == pytest.approx(1 / 3)
    assert stats["label_share"] == pytest.approx({"negative": 1 / 3, "neutral": 0.0, "positive": 2 / 3}, abs=1e-3)
    assert summarise(pd.DataFrame()) == {"predictions": 0}
