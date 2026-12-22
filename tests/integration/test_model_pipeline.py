"""Integration tests: real trained models working with every service module."""
import json

import numpy as np
import pytest

from src import config
from src.batch import analyse
from src.explain import explain
from src.monitoring import PredictionLogger, summarise
from src.preprocessing import TextCleaner, clean_for_classical
from src.registry import load_registry
from src.sentences import analyse_segments


@pytest.mark.req("FR-01", "FR-04", "FR-05")
def test_enhanced_end_to_end(enhanced):
    text = "Great taste but the packaging was terrible. Will not order again."
    result = enhanced.predict(text)
    assert result.label == "negative" and not result.uncertain
    words = explain(enhanced.model, text, result.label)
    assert not words.empty and "terrible" in " ".join(words["word"])
    assert analyse_segments(enhanced, text).mixed


@pytest.mark.req("FR-08", "FR-01")
@pytest.mark.parametrize("key", ["enhanced", "legacy"])
def test_both_models_share_one_interface(key, enhanced, legacy):
    predictor = {"enhanced": enhanced, "legacy": legacy}[key]
    result = predictor.predict("I really enjoyed this tea")
    assert result.label in config.LABELS
    assert explain(predictor.model, "I really enjoyed this tea", result.label) is not None
    assert len(predictor.predict_batch(["good", "bad"])) == 2


@pytest.mark.req("NFR-04")
def test_deployed_pipeline_cleans_text_itself(enhanced):
    pipeline = enhanced.model.pipeline
    assert isinstance(pipeline.named_steps["clean"], TextCleaner)
    raw = ["Wasn't GOOD at all!!<br />Never again", "Lovely tea :)"]
    manual = pipeline.named_steps["model"].predict_proba([clean_for_classical(t) for t in raw])
    assert np.allclose(pipeline.predict_proba(raw), manual)


@pytest.mark.req("FR-06", "FR-07")
def test_batch_on_golden_reviews_with_labels(enhanced, golden):
    res = analyse(enhanced, golden, "text", label_column="label")
    assert len(res.results) == len(golden)
    assert res.evaluation["evaluated"] == len(golden)
    assert res.evaluation["accuracy"] >= 0.9


@pytest.mark.req("FR-11", "NFR-05")
def test_prediction_logging_round_trip(enhanced, tmp_path):
    logger = PredictionLogger(path=tmp_path / "p.jsonl", enabled=True)
    text = "Lovely tea, will buy again"
    logger.log_prediction("enhanced", text, enhanced.predict(text))
    res = analyse(enhanced, golden_df := __import__("pandas").DataFrame({"t": ["good", "bad"]}), "t")
    logger.log_batch("enhanced", res.texts, res.results, res.total_ms)
    stats = summarise(logger.load())
    assert stats["predictions"] == 1 + len(golden_df) and stats["by_model"] == {"enhanced": 3}
    assert text not in logger.path.read_text()


@pytest.mark.req("FR-09")
def test_metrics_file_matches_registry_and_test_set():
    meta = json.loads(config.METRICS_FILE.read_text())
    models = {r["model"]: r for r in meta["results"]}
    assert meta["deployed_model"] in models and "Legacy_LR" in models
    assert "Linear SVM" in load_registry()["models"]["enhanced"]["display_name"]
    for r in meta["results"]:
        assert np.array(r["cm_test"]).sum() == meta["data"]["test_size"]


@pytest.mark.req("FR-04", "FR-08")
@pytest.mark.parametrize("key", ["enhanced", "legacy"])
def test_highlight_works_for_both_models(key, enhanced, legacy):
    from src.explain import highlight
    predictor = {"enhanced": enhanced, "legacy": legacy}[key]
    out = highlight(predictor.model, "Terrible taste, never again.", "negative")
    assert "Terrible" in out and "span" in out
