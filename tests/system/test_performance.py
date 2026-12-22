"""System tests for non-functional performance requirements (CPU only)."""
import time

import numpy as np
import pytest

from src.predictor import SentimentPredictor
from src.registry import create_model


@pytest.mark.req("NFR-01")
def test_single_prediction_latency_p95(enhanced, golden):
    texts = golden["text"].tolist() * 4
    enhanced.predict(texts[0])  # warm-up
    times = []
    for t in texts:
        start = time.perf_counter()
        enhanced.predict(t)
        times.append((time.perf_counter() - start) * 1000)
    assert np.percentile(times, 95) < 50


@pytest.mark.req("NFR-02")
def test_batch_throughput_1000_reviews(enhanced, golden):
    texts = (golden["text"].tolist() * 34)[:1000]
    start = time.perf_counter()
    out = enhanced.predict_batch(texts)
    assert len(out) == 1000 and time.perf_counter() - start < 5


@pytest.mark.req("NFR-01")
def test_model_load_time():
    start = time.perf_counter()
    SentimentPredictor(create_model("enhanced"))
    assert time.perf_counter() - start < 10
