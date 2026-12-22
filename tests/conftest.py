"""Shared fixtures and the requirements traceability report."""
import os
import tempfile
from collections import defaultdict
from pathlib import Path

# Keep test logs out of the project folder (must be set before src.config is imported)
os.environ.setdefault("SENTIMENT_LOG_DIR", tempfile.mkdtemp(prefix="sentiment_logs_"))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.predictor import EnhancedModel, SentimentPredictor  # noqa: E402
from src.preprocessing import TextCleaner  # noqa: E402
from src.registry import create_model  # noqa: E402
from tests.requirements_catalog import REQUIREMENTS  # noqa: E402

DATA = Path(__file__).parent / "data"
ROOT = Path(__file__).parent.parent

TINY_TRAIN = [
    ("great tasty love it excellent", "positive"), ("love this tea best ever", "positive"),
    ("wonderful product very happy", "positive"), ("excellent flavour will buy again", "positive"),
    ("terrible awful taste never again", "negative"), ("bad product broken waste of money", "negative"),
    ("horrible smell threw it away", "negative"), ("worst coffee disgusting", "negative"),
    ("okay average nothing special", "neutral"), ("fine but a bit expensive", "neutral"),
    ("decent taste average price", "neutral"), ("not bad not great just okay", "neutral"),
]


# ---------- fixtures ----------

@pytest.fixture(scope="session")
def enhanced():
    return SentimentPredictor(create_model("enhanced"))


@pytest.fixture(scope="session")
def legacy():
    return SentimentPredictor(create_model("legacy"))


@pytest.fixture(scope="session")
def tiny_pipeline_path(tmp_path_factory):
    """Small pipeline with the same structure as the deployed one, trained in milliseconds."""
    texts, labels = zip(*TINY_TRAIN)
    inner = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=500))])
    pipe = Pipeline([("clean", TextCleaner()), ("model", inner)]).fit(list(texts), list(labels))
    path = tmp_path_factory.mktemp("tiny") / "tiny_pipeline.joblib"
    joblib.dump(pipe, path)
    return path


@pytest.fixture
def tiny_predictor(tiny_pipeline_path):
    return SentimentPredictor(EnhancedModel(tiny_pipeline_path))


@pytest.fixture(scope="session")
def golden():
    return pd.read_csv(DATA / "golden_reviews.csv")


# ---------- requirements traceability ----------

_reqs = defaultdict(list)
_outcomes = {}


def pytest_configure(config):
    config.addinivalue_line("markers", "req(*ids): requirement IDs verified by this test")


def pytest_collection_modifyitems(items):
    for item in items:
        for mark in item.iter_markers("req"):
            for rid in mark.args:
                assert rid in REQUIREMENTS, f"{item.nodeid} references unknown requirement {rid}"
                _reqs[rid].append(item.nodeid)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        _outcomes[item.nodeid] = report.outcome


def pytest_sessionfinish(session):
    if not _outcomes or session.config.getoption("collectonly"):
        return
    rows = []
    for rid, text in REQUIREMENTS.items():
        tests = _reqs.get(rid, [])
        results = [_outcomes.get(t, "not run") for t in tests]
        passed, skipped = results.count("passed"), results.count("skipped")
        if not tests:
            status = "NO TESTS"
        elif "failed" in results:
            status = "FAIL"
        elif passed:
            status = "PASS" + (f" ({skipped} skipped)" if skipped else "")
        else:
            status = "NOT RUN"
        rows.append((rid, text, len(tests), passed, status))

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows, columns=["Requirement", "Description", "Tests", "Passed", "Status"])
    df.to_csv(out / "traceability.csv", index=False)
    lines = ["# Requirements traceability matrix", "",
             "Generated automatically by the test suite (tests/conftest.py).", "",
             "| Requirement | Description | Tests | Passed | Status |", "|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in rows]
    lines += ["", "## Tests per requirement", ""]
    for rid in REQUIREMENTS:
        lines.append(f"**{rid}**")
        lines += [f"- `{t}` - {_outcomes.get(t, 'not run')}" for t in _reqs.get(rid, [])] or ["- none"]
        lines.append("")
    (out / "traceability.md").write_text("\n".join(lines))
