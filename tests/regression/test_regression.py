"""Regression tests: catch unintended changes in model behaviour and confirm fixed defects stay fixed."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src import config
from src.registry import load_registry

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.req("NFR-03")
def test_golden_snapshot_unchanged(enhanced, golden):
    snap = json.loads((DATA / "golden_snapshot.json").read_text())
    if snap["model_sha256"] != load_registry()["models"]["enhanced"]["sha256"]["pipeline"]:
        pytest.fail("Model file changed. If retraining was intended run scripts/update_golden_snapshot.py")
    preds = enhanced.predict_batch(golden["text"].tolist())
    assert preds["prediction"].tolist() == [p["prediction"] for p in snap["predictions"]]
    expected = np.array([p["probabilities"] for p in snap["predictions"]])
    assert np.allclose(preds[["prob_negative", "prob_neutral", "prob_positive"]].to_numpy(), expected, atol=1e-3)


@pytest.mark.req("NFR-03")
def test_golden_accuracy_beats_original(enhanced, legacy, golden):
    new = (enhanced.predict_batch(golden["text"].tolist())["prediction"] == golden["label"]).mean()
    old = (legacy.predict_batch(golden["text"].tolist())["prediction"] == golden["label"]).mean()
    assert new >= 0.9
    assert new - old >= 0.3


@pytest.mark.req("NFR-03", "NFR-04")
@pytest.mark.parametrize("text, label", [
    ("Terrible taste, never buying again. Not good.", "negative"),        # original said positive
    ("Absolutely love this coffee, will definitely buy again.", "positive"),
    ("It was okay, nothing special.", "neutral"),                          # original never predicted neutral
    ("Not bad, but a bit too expensive for the size.", "neutral"),
])
def test_original_defects_are_fixed(enhanced, legacy, text, label):
    assert enhanced.predict(text).label == label
    assert legacy.predict(text).label != label  # documents the defect in the original model


@pytest.mark.req("NFR-03")
def test_original_model_almost_never_predicts_neutral(legacy, golden):
    neutral = golden[golden["label"] == "neutral"]["text"].tolist()
    assert (legacy.predict_batch(neutral)["prediction"] == "neutral").mean() < 0.2


@pytest.mark.req("NFR-03")
def test_recorded_training_metrics_show_improvement():
    meta = json.loads(config.METRICS_FILE.read_text())
    res = {r["model"]: r for r in meta["results"]}
    new, old = res[meta["deployed_model"]], res["Legacy_LR"]
    assert new["macro_f1"] >= 0.70 and new["macro_f1"] - old["macro_f1"] >= 0.3
    assert new["neutral_recall"] > 0.5 > old["neutral_recall"]


@pytest.mark.req("NFR-03")
@pytest.mark.skipif(not (DATA / "regression_sample.csv").exists(),
                    reason="run scripts/make_regression_sample.py to enable")
def test_accuracy_on_held_out_sample(enhanced):
    sample = pd.read_csv(DATA / "regression_sample.csv")
    meta = json.loads(config.METRICS_FILE.read_text())
    recorded = {r["model"]: r for r in meta["results"]}[meta["deployed_model"]]["macro_f1"]
    preds = enhanced.predict_batch(sample["text"].tolist())["prediction"]
    assert f1_score(sample["label"], preds, average="macro") >= recorded - 0.05
